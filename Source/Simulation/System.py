"""Discrete system of a model: matrices, nonlinear terms and boundary conditions, independent of the physics.

A physics builds a System from the operators (diffusion, convection, mass, sources), pointwise
laws (reactions, nonlinear boundary coefficients) and boundary conditions. The solvers only see:

    linear(x)                -> A, b      the system A x = b (Newton-linearized if there are nonlinear terms)
    residual_and_tangent(x)  -> J, R      Newton: dx = -J^-1 R
    residual(x)              -> R         the same R, without the tangent
    mass()                   -> M         for transient studies
    is_dirichlet / dirichlet_value        constrained dofs

Conventions: the residual is R = A x - b + (nonlinear terms). Dirichlet dofs are identity rows with
R = x - value (b = value). Fluxes are outgoing: Neumann q = -k dT/dn, Robin q = h (T - T_ext).
Boundary conditions act on boundary facets (points in 1D, edges in 2D, faces in 3D).
"""

import numpy as np
import scipy.sparse as sp

import Source.Simulation.Operators as ops
from Source.Simulation.PointwiseLaw import PointwiseLaw, cached_law


class VolumeLawTerm:

    """R_out += sign * integral of N_i f_out(u), with u the input fields at the Gauss points."""

    def __init__(self, system, law, inputs, outputs, sign=-1.0):
        self.system = system
        self.law = law
        self.inputs = inputs
        self.outputs = outputs
        self.sign = sign

    def contribution(self, x, tangent=True):

        system, disc, layout = self.system, self.system.disc, self.system.layout

        fields = layout.split(x)
        U = disc.interpolate(np.stack([fields[n] for n in self.inputs], axis=-1))  # (nel, ngp, nin)
        shape = disc.detJw.shape

        if not tangent:
            values = self.law.values(U.reshape(-1, len(self.inputs))).reshape(shape + (len(self.outputs),))
            R = np.zeros(layout.ndof)
            for o, out in enumerate(self.outputs):
                fe = self.sign * np.einsum('eg,gi,eg->ei', disc.detJw, disc.N, values[..., o])
                R += layout.scatter_vector(fe, layout.element_dofs(disc.conn, out))
            return R, None

        values, derivatives = self.law(U.reshape(-1, len(self.inputs)))
        values = values.reshape(shape + (len(self.outputs),))
        derivatives = derivatives.reshape(shape + (len(self.outputs), len(self.inputs)))

        R = np.zeros(layout.ndof)
        J = sp.csr_matrix((layout.ndof, layout.ndof))

        for o, out in enumerate(self.outputs):
            rows = layout.element_dofs(disc.conn, out)

            fe = self.sign * np.einsum('eg,gi,eg->ei', disc.detJw, disc.N, values[..., o])
            R += layout.scatter_vector(fe, rows)

            for j, inp in enumerate(self.inputs):
                cols = layout.element_dofs(disc.conn, inp)
                Ke = self.sign * np.einsum('eg,gi,eg,gj->eij', disc.detJw, disc.N, derivatives[..., o, j], disc.N)
                J = J + layout.scatter_matrix(Ke, rows, cols)

        return R, J


class DiffusionLawTerm:

    """R_field += integral of k(u) grad(field) . grad(N_i), with k a pointwise law of the input fields.

    Nonlinear diffusion: conductivity k(T), diffusivity D(c, T), viscosity, ... The tangent has the
    usual stiffness part, integral of k grad(N_i) . grad(N_j), plus the dependence of k on the inputs,
    integral of (dk/du_m) (grad(field) . grad(N_i)) N_j, which couples the field with every input.
    """

    def __init__(self, system, law, field, inputs):
        self.system = system
        self.law = law
        self.field = field
        self.inputs = inputs

    def contribution(self, x, tangent=True):

        system, disc, layout = self.system, self.system.disc, self.system.layout
        n_in = len(self.inputs)

        fields = layout.split(x)
        U = disc.interpolate(np.stack([fields[n] for n in self.inputs], axis=-1))   # (nel, ngp, nin)
        shape = disc.detJw.shape

        if tangent:
            k, dk = self.law(U.reshape(-1, n_in))
            dk = dk.reshape(shape + (n_in,))
        else:
            k = self.law.values(U.reshape(-1, n_in))
        k = k.reshape(shape)

        phi = fields[self.field][disc.conn]                       # (nel, nne)
        grad = np.einsum('egia,ei->ega', disc.B, phi)             # (nel, ngp, dim)

        rows = layout.element_dofs(disc.conn, self.field)

        Re = np.einsum('eg,egia,ega,eg->ei', disc.detJw, disc.B, grad, k)
        R = layout.scatter_vector(Re, rows)

        if not tangent:
            return R, None

        Ke = np.einsum('eg,eg,egia,egja->eij', disc.detJw, k, disc.B, disc.B)
        J = layout.scatter_matrix(Ke, rows, rows)

        for m, name in enumerate(self.inputs):
            Km = np.einsum('eg,eg,egia,ega,gj->eij', disc.detJw, dk[..., m], disc.B, grad, disc.N)
            J = J + layout.scatter_matrix(Km, rows, layout.element_dofs(disc.conn, name))

        return R, J


def value_gradient_basis(disc, nc):

    """W (nel, ngp, nne, nc, nc * (1 + dim)) mapping the element values of a field to its values and gradients.

    At a Gauss point, w_k = sum_{j, c} W[j, c, k] x_{j c} with w = (u_0, ..., u_{nc-1}, du_0/dx_0, ..., du_0/dx_{dim-1},
    du_1/dx_0, ..., du_{nc-1}/dx_{dim-1}). The same array gives the test functions of a weak residual:
    R_{i a} = integral of sum_k W[i, a, k] r_k, with r = (s_0, ..., s_{nc-1}, F_00, ..., F_{nc-1, dim-1}) tested by
    N_i (s) and by dN_i/dx_b (F).
    """

    nel, ngp, nne, dim = disc.B.shape
    W = np.zeros((nel, ngp, nne, nc, nc * (1 + dim)))

    for c in range(nc):
        W[:, :, :, c, c] = disc.N[None]
        W[:, :, :, c, nc + c * dim: nc + (c + 1) * dim] = disc.B

    return W


class GradientLawTerm:

    """Weak residual given pointwise as a function of the values and gradients of the input fields.

    The law receives, for each input field in order, its values (nc) followed by its gradient (nc * dim, row
    by row: du_0/dx_0, du_0/dx_1, ...). It returns, for each output field in order, a source s (nc), tested by
    N_i, followed by a flux F (nc * dim, row by row), tested by grad(N_i):

        R_{i a} += sign * integral of (N_i s_a + dN_i/dx_b F_ab)

    Examples: nonlinear diffusion F = k(u, |grad u|) grad u (p-Laplacian, power-law fluid), convection
    s = c v . grad(u) with v another field, viscous stress F = 2 mu(gamma_dot) eps(u). The tangent comes from the
    law's automatic derivatives with respect to every value and gradient, so it couples outputs and inputs.

    compiled: the contractions with the basis use its structure (N and grad N per node, Source/Simulation/LawKernel.py) and are
    compiled with jax; False keeps the dense basis W below, their reference.
    """

    compiled = True

    def __init__(self, system, law, inputs, outputs, sign=1.0, gauss_inputs=None):
        self.system = system
        self.law = law
        self.inputs = inputs
        self.outputs = outputs
        self.sign = sign
        self.gauss_inputs = gauss_inputs      # known data at the Gauss points (nel, ngp, k), appended to the law's input
        self._basis = {}

    def _W(self, nc):

        if nc not in self._basis:
            self._basis[nc] = value_gradient_basis(self.system.disc, nc)

        return self._basis[nc]

    def _slices(self, names):

        dim, layout = self.system.disc.dim, self.system.layout
        out, start = [], 0

        for name in names:
            nc = layout.spec(name).ncomp
            out.append((name, nc, slice(start, start + nc * (1 + dim))))
            start += nc * (1 + dim)

        return out, start

    def contribution(self, x, tangent=True):

        disc, layout = self.system.disc, self.system.layout
        nel, ngp, nne, _ = disc.B.shape

        inputs, n_in = self._slices(self.inputs)
        outputs, n_out = self._slices(self.outputs)

        fields = layout.split(x)
        if self.compiled:
            from Source.Simulation import LawKernel
            if getattr(self, '_phi', None) is None:
                self._phi = LawKernel.node_basis(disc)
            U = np.concatenate([LawKernel.gather(self._phi, np.asarray(fields[name], dtype=float)[disc.conn].reshape(nel, nne, nc))
                                for name, nc, _ in inputs], axis=-1)
        else:
            U = np.concatenate([np.einsum('egjck,ejc->egk', self._W(nc), fields[name][disc.conn].reshape(nel, nne, nc))
                                for name, nc, _ in inputs], axis=-1)
        if self.gauss_inputs is not None:
            U = np.concatenate([U, self.gauss_inputs], axis=-1)
        n_law = U.shape[-1]

        if tangent:
            values, derivatives = self.law(U.reshape(-1, n_law))
        else:
            values = self.law.values(U.reshape(-1, n_law))

        if values.shape[1] != n_out:
            raise ValueError(f"La ley devuelve {values.shape[1]} valores por punto; se esperaban {n_out} "
                             f"(fuente y flujo de {self.outputs}).")

        values = values.reshape(nel, ngp, n_out)

        R = np.zeros(layout.ndof)

        if self.compiled:
            return self._compiled_assembly(LawKernel, x, values, None if not tangent else derivatives, inputs, outputs, n_in)

        if not tangent:
            for out, nc_o, so in outputs:
                Re = self.sign * np.einsum('eg,egiak,egk->eia', disc.detJw, self._W(nc_o), values[..., so], optimize=True)
                R += layout.scatter_vector(Re.reshape(nel, -1), layout.element_dofs(disc.conn, out))
            return R, None

        derivatives = derivatives.reshape(nel, ngp, n_out, n_law)[..., :n_in]
        J = sp.csr_matrix((layout.ndof, layout.ndof))

        for out, nc_o, so in outputs:
            Wo = self._W(nc_o)
            rows = layout.element_dofs(disc.conn, out)

            Re = self.sign * np.einsum('eg,egiak,egk->eia', disc.detJw, Wo, values[..., so], optimize=True)
            R += layout.scatter_vector(Re.reshape(nel, -1), rows)

            for inp, nc_i, si in inputs:
                Ke = self.sign * np.einsum('eg,egiak,egkl,egjcl->eiajc', disc.detJw, Wo, derivatives[..., so, si],
                                           self._W(nc_i), optimize=True)
                J = J + layout.scatter_matrix(Ke.reshape(nel, nne * nc_o, nne * nc_i), rows,
                                              layout.element_dofs(disc.conn, inp))

        return R, J

    def _compiled_assembly(self, kernel, x, values, derivatives, inputs, outputs, n_in):

        """R and J (None without derivatives) from the law's values and derivatives, with the contractions of LawKernel."""

        disc, layout = self.system.disc, self.system.layout
        nel, ngp, nne, _ = disc.B.shape
        w = disc.detJw

        R = np.zeros(layout.ndof)
        for out, nc_o, so in outputs:
            Re = kernel.residual(w, self._phi, values[..., so], self.sign)
            R += np.bincount(layout.element_dofs(disc.conn, out).ravel(), weights=Re.ravel(), minlength=layout.ndof)

        if derivatives is None:
            return R, None

        n_law = derivatives.shape[-1]
        derivatives = derivatives.reshape(nel, ngp, -1, n_law)[..., :n_in]
        J = sp.csr_matrix((layout.ndof, layout.ndof))
        for out, nc_o, so in outputs:
            rows = layout.element_dofs(disc.conn, out)
            for inp, nc_i, si in inputs:
                D = derivatives[..., so, si]
                if not np.any(D):
                    continue
                Ke = kernel.tangent(w, self._phi, np.ascontiguousarray(D), nc_o, nc_i, self.sign)
                J = J + layout.scatter_matrix(Ke, rows, layout.element_dofs(disc.conn, inp))

        return R, J


class FacetLawTerm:

    """R_out += sign * boundary integral of N_i f_out(u), with u the input fields on the facets."""

    def __init__(self, system, law, facets, inputs, outputs, sign=1.0):
        self.system = system
        self.law = law
        self.facets = facets
        self.inputs = inputs
        self.outputs = outputs
        self.sign = sign

    def contribution(self, x, tangent=True):

        layout, fs = self.system.layout, self.facets

        fields = layout.split(x)
        U_nodes = np.stack([fields[n] for n in self.inputs], axis=-1)           # (n_nodes, nin)
        U = np.einsum('qk,fkn->fqn', fs.N, U_nodes[fs.nodes])                   # (nf, nq, nin)
        shape = fs.detJw.shape

        if not tangent:
            values = self.law.values(U.reshape(-1, len(self.inputs))).reshape(shape + (len(self.outputs),))
            R = np.zeros(layout.ndof)
            for o, out in enumerate(self.outputs):
                fe = self.sign * np.einsum('fq,qi,fq->fi', fs.detJw, fs.N, values[..., o])
                R += layout.scatter_vector(fe, layout.element_dofs(fs.nodes, out))
            return R, None

        values, derivatives = self.law(U.reshape(-1, len(self.inputs)))
        values = values.reshape(shape + (len(self.outputs),))
        derivatives = derivatives.reshape(shape + (len(self.outputs), len(self.inputs)))

        R = np.zeros(layout.ndof)
        J = sp.csr_matrix((layout.ndof, layout.ndof))

        for o, out in enumerate(self.outputs):
            rows = layout.element_dofs(fs.nodes, out)

            fe = self.sign * np.einsum('fq,qi,fq->fi', fs.detJw, fs.N, values[..., o])
            R += layout.scatter_vector(fe, rows)

            for j, inp in enumerate(self.inputs):
                cols = layout.element_dofs(fs.nodes, inp)
                Ke = self.sign * np.einsum('fq,qi,fq,qj->fij', fs.detJw, fs.N, derivatives[..., o, j], fs.N)
                J = J + layout.scatter_matrix(Ke, rows, cols)

        return R, J


class System:

    def __init__(self, disc, layout):

        self.disc = disc
        self.layout = layout

        n = layout.ndof
        self._A = sp.csr_matrix((n, n))
        self._b = np.zeros(n)
        self._M = sp.csr_matrix((n, n))
        self._terms = []

        # The current time step, set by the transient solver (x' = alpha x + beta, theta, x_old, dt). None in steady studies.
        self.time = None

        # Dofs that must stay positive (turbulent k and omega, ...): the Newton solvers limit their steps accordingly
        self.positive = np.zeros(n, dtype=bool)
        self.positive_floor = np.zeros(n)

        # Functions of the state that say if it is acceptable: the nonlinear solvers treat any other state as a failed step
        self._admissible = []

        # Rows of a constraint (the pressure of an incompressible flow): they never get a pseudo-time term
        self.constraint = np.zeros(n, dtype=bool)
        # Rows without a mass matrix that still evolve in time, through a term that reads the step (the pressure of a compressible
        # flow): they count when the transient Newton decides that an update is negligible
        self.evolving = np.zeros(n, dtype=bool)

        self.is_dirichlet = np.zeros(n, dtype=bool)
        self.dirichlet_value = np.zeros(n)

        # Field restricted to the linear subspace of a quadratic mesh (restrict_to_linear_subspace)
        self._restriction = None
        self._subspace_rows = None
        self._subspace_relations = None
        self._subspace_keep = None
        self._ties = None           # {dof: ([(master, weight)], offset)}: restrict_to_linear_subspace, tie_dofs and tie_periodic
        self._tie_offset = None

        # Boundary conditions multiplied by f(t) in transient studies: (dofs, values at f = 1, f) and (vector at f = 1, f)
        self._timed_dirichlet = []
        self._timed_vectors = []
        self._timed_factors = []
        # Terms that depend on the time themselves (term.set_time(t)): parts that move through the mesh
        self._timed_terms = []

    @property
    def time_dependent(self):
        return bool(self._timed_dirichlet or self._timed_vectors or self._timed_terms)

    def set_time(self, t):

        """Evaluates the boundary conditions with a time function at t. Steady studies never call it: they see f = 1."""

        for dofs, values, f in self._timed_dirichlet:
            self.dirichlet_value[dofs] = values * np.asarray(f(t), dtype=float)   # a number, or one value per component

        for k, (vector, f) in enumerate(self._timed_vectors):
            factor = float(f(t))
            self._b = self._b + (factor - self._timed_factors[k]) * vector
            self._timed_factors[k] = factor

        for term in self._timed_terms:
            term.set_time(t)

    def restrict_to_linear_subspace(self, field):

        """Makes a field linear (bilinear) in every element of a quadratic mesh: the pressure of Taylor-Hood, the
        conformation of the viscoelastic modes. Each component is restricted; call once per field.

        The field stays on all the nodes, and the non-vertex ones follow their vertices, x_m = sum w_v x_v. That is the
        space x = T x_v, so the test functions are T^T N: the row of a vertex gathers w_v times the rows of its
        dependent nodes (self._restriction = T^T), whose own rows become the relation (self._subspace_rows). Those rows
        are constraints, also in pseudo-time.
        """

        disc, layout = self.disc, self.layout
        n = layout.ndof

        if self._subspace_relations is None:
            relations = {}
            for conn in disc.conn:
                for node, combination in disc.element.linear_subspace:
                    relations[int(conn[node])] = [(int(conn[v]), w) for v, w in combination]
            self._subspace_relations = relations

        dependent = sorted(self._subspace_relations)

        for c in range(layout.spec(field).ncomp):
            dofs = layout.dofs(field)[:, c]
            self._add_relations({int(dofs[m]): [(int(dofs[v]), w) for v, w in combination]
                                 for m, combination in self._subspace_relations.items()}, check=False)
            self.constraint[dofs[dependent]] = True

        self._build_restriction()

    def _start_restriction(self):

        if self._subspace_keep is None:
            self._subspace_keep = np.ones(self.layout.ndof)
            self._ties = {}
            self._tie_offset = np.zeros(self.layout.ndof)

    def _add_relations(self, relations, offsets=None, check=True):

        self._start_restriction()
        for d, combination in relations.items():
            if check and d in self._ties:
                raise ValueError(f"El grado de libertad {d} ya esta ligado.")
            self._ties[d] = (list(combination), 0.0 if offsets is None else float(offsets.get(d, 0.0)))
            self._subspace_keep[d] = 0.0

    def _resolved(self):

        """The relations written on free dofs only: a master that is tied itself is replaced by its own relation (chains: the pressure of a
        Taylor-Hood edge node follows its vertices, which follow those of a periodic face)."""

        done, active = {}, set()

        def resolve(d):
            if d in done:
                return done[d]
            if d in active:
                raise ValueError(f"Relaciones circulares entre grados de libertad (en {d}).")
            active.add(d)
            combination, offset = self._ties[d]
            weights = {}
            for m, w in combination:
                if m in self._ties:
                    sub, sub_offset = resolve(m)
                    offset += w * sub_offset
                    for k, v in sub.items():
                        weights[k] = weights.get(k, 0.0) + w * v
                else:
                    weights[m] = weights.get(m, 0.0) + w
            active.discard(d)
            done[d] = (weights, offset)
            return done[d]

        for d in self._ties:
            resolve(d)
        return done

    def _build_restriction(self):

        n = self.layout.ndof
        rows, cols, vals = [], [], []
        self._tie_offset = np.zeros(n)
        for d, (weights, offset) in self._resolved().items():
            self._tie_offset[d] = offset
            for m, w in weights.items():
                rows.append(m), cols.append(d), vals.append(w)
        T_t = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        self._restriction = (sp.diags(self._subspace_keep) + T_t).tocsr()
        self._subspace_rows = (sp.diags(1.0 - self._subspace_keep) - T_t.T).tocsr()
        if not np.any(self._tie_offset):
            self._tie_offset = None

    def tie_dofs(self, relations, offsets=None):

        """Linear relations between dofs, x_d = sum w x_m (+ offsets[d]) for each {d: [(m, w), ...]}: a velocity component that follows the
        others at a node (u . n = 0 on a wall that is not aligned with the axes), the two sides of a periodic boundary. The same elimination
        as restrict_to_linear_subspace: the row of d becomes the relation and the rows of the masters gather w times the row of d (the test
        functions follow the constraint). A dof is tied once; a master may be tied itself (the chain is resolved down to free dofs)."""

        self._add_relations(relations, offsets)
        for d in relations:
            self.constraint[d] = True
        self._build_restriction()

    def tied(self, d):
        return self._ties is not None and d in self._ties

    def tie_periodic(self, pairs, rotation=None, jumps=None, facets=None):

        """Periodic boundary: every field at the node `slave` equals the field at `master` for each (slave, master) in pairs, the nodes where
        the boundary meets its periodic image. rotation: the matrix R of the map from the slave side to the master side; vector fields of the
        dimension of the mesh then follow u_slave = R^T u_master. jumps: {field: d}, field(master) = field(slave) + d (the rise of the pressure
        over one period). Dofs already tied (Taylor-Hood edge nodes, walls in any direction) are left: their masters carry the condition.
        A Dirichlet value on the slave side moves to the master (the pressure reference of a closed flow); on both sides, the dof is left.

        A jump of the pressure 'p' also acts on the velocity 'u': the pressure enters the weak form without a derivative, and the elements on
        the slave side stand for those one period beyond the master side, where it is higher by the jump. Their rows, gathered by the master,
        get -jump integral N n over the slave facets (`facets`, outward normal n), the traction jump n."""

        layout, dim = self.layout, self.disc.dim
        jumps = jumps or {}
        relations, offsets = {}, {}
        for name in layout.names:
            dofs = layout.dofs(name)
            ncomp = dofs.shape[1]
            rotate = rotation is not None and ncomp > 1
            if rotate and ncomp != dim:
                raise ValueError(f"Periodicidad con giro: el campo '{name}' tiene {ncomp} componentes y no es un vector del espacio.")
            if name in jumps and ncomp != 1:
                raise ValueError(f"El salto periodico del campo '{name}' solo se admite en campos escalares.")
            jump = float(jumps.get(name, 0.0))
            for slave, master in pairs:
                for a in range(ncomp):
                    d = int(dofs[slave, a])
                    if self.tied(d) or d in relations:
                        continue
                    if rotate:
                        combination = [(int(dofs[master, b]), float(rotation[b, a])) for b in range(ncomp) if rotation[b, a] != 0.0]
                    else:
                        combination = [(int(dofs[master, a]), 1.0)]
                    masters = [m for m, _ in combination]
                    if self.is_dirichlet[d]:
                        if all(self.is_dirichlet[m] for m in masters):
                            continue
                        if len(combination) != 1:
                            raise ValueError(f"Periodicidad con giro: el nodo {slave} tiene una componente de '{name}' impuesta y su imagen no.")
                        m = masters[0]
                        self.set_dirichlet([m], self.dirichlet_value[d] + jump)
                        self.is_dirichlet[d] = False
                    relations[d] = combination
                    if jump:
                        offsets[d] = -jump
        if relations:
            self.tie_dofs(relations, offsets)
        if jumps.get('p') and 'u' in layout.names:
            if facets is None:
                raise ValueError("Salto periodico de la presion: faltan las facetas del lado esclavo.")
            fs = self.disc.facets(facets)
            self.add_traction('u', fs, float(jumps['p']) * fs.normals)

    def _restrict(self, R, x=None):

        """Applies the rows of restrict_to_linear_subspace to a residual at x, or to a right-hand side (x = None)."""

        if self._restriction is None:
            return R

        R = self._restriction @ R

        return R if x is None else R + self._subspace_rows @ x

    def _restrict_matrix(self, J):

        if self._restriction is None:
            return J

        return self._restriction @ J + self._subspace_rows

    def require_positive(self, dofs, floor=0.0):

        """Marks dofs whose values must stay above `floor`: the Newton updates clip them (clip_positive)."""

        self.positive[np.asarray(dofs, dtype=int)] = True
        self.positive_floor[np.asarray(dofs, dtype=int)] = floor

    def clip_positive(self, x):

        """x with its positive dofs raised to at least their floor (local clipping of a Newton update). Dirichlet dofs keep
        their values: k = 0 on a wall is exact, and raising it would leave a residual that never vanishes."""

        clipped = self.positive & ~self.is_dirichlet

        if not np.any(clipped):
            return x

        x = x.copy()
        x[clipped] = np.maximum(x[clipped], self.positive_floor[clipped])
        return x

    def hold_clipped(self, J, R, x):

        """J and R with the rows of the dofs held at their floor, with a residual that pushes them below it (J dx = -R).

        k >= 0 is an inequality, whose solution leaves a positive residual where k = 0: the clip of the update alone keeps asking
        for what it never gets, and the residual cannot close. A held dof has no equation (dx = 0, no residual), and it comes
        back as soon as its residual changes sign (semi-smooth Newton: Hintermueller, Ito & Kunisch 2002)."""

        held = self.positive & ~self.is_dirichlet & (x <= self.positive_floor) & (R > 0.0)

        if not np.any(held):
            return J, R

        R = R.copy()
        R[held] = 0.0
        return (sp.diags((~held).astype(float)) @ J + sp.diags(held.astype(float))).tocsr(), R

    def require_admissible(self, check):

        """Adds a condition on the state, check(x) -> bool: a trial state that fails it counts as a non-finite residual."""

        self._admissible.append(check)

    def is_admissible(self, x):
        return all(check(x) for check in self._admissible)

    def negligible_update(self, update, x, tol=1e-10):

        """True if the update moves the dofs with an equation of their own by less than tol of the size of each field. Those of
        constraints and Dirichlet conditions do not count: a pressure that is exactly zero has no size to compare with."""

        moving = ~(self.is_dirichlet | self.constraint)

        for name in self.layout.names:
            dofs = self.layout.dofs(name).ravel()
            if np.abs(update[dofs][moving[dofs]]).max(initial=0.0) > tol * max(np.abs(x[dofs]).max(), 1e-30):
                return False

        return True

    def require_constraint(self, dofs):

        """Marks dofs whose rows are a constraint rather than an evolution equation (no pseudo-time on them)."""

        self.constraint[np.asarray(dofs, dtype=int)] = True

    def field_scales(self, x):

        """Per dof, the magnitude of its field (largest of the state and the Dirichlet values; 1 if they are negligible).

        It expresses the residual of every field relative to its own size, so that a field of order 1e6 (omega next to a
        wall) does not hide the others in the norm that decides the Newton steps. Below 1e-10 a field counts as zero: the
        round-off of a pressure that is exactly zero (1e-17) would otherwise turn the round-off of its rows into a large
        residual, and Newton would never stop."""

        scales = np.ones(self.layout.ndof)

        for name in self.layout.names:
            dofs = self.layout.dofs(name).ravel()
            size = max(np.max(np.abs(x[dofs])), np.max(np.abs(self.dirichlet_value[dofs])))
            if size > 1e-10:
                scales[dofs] = size

        return scales

    def relaxation_weights(self, relaxation):

        """Per dof, the fraction of the Newton update it takes, from a {field: factor} dict (default 1)."""

        weights = np.ones(self.layout.ndof)

        for name, factor in (relaxation or {}).items():
            if name not in self.layout.names:
                raise ValueError(f"Subrelajacion de un campo desconocido: {name!r} (campos: {list(self.layout.names)}).")
            weights[self.layout.dofs(name).ravel()] = factor

        return weights

    @property
    def is_linear(self):

        """True if the system has no nonlinear terms: A, b and the tangent do not depend on the state."""

        return not self._terms

    # ----- building blocks -----

    def add_matrix(self, A):
        self._A = self._A + A

    def add_vector(self, b):

        """Adds b to the right-hand side (the residual is A x - b)."""

        self._b = self._b + b

    def add_mass(self, M):
        self._M = self._M + M

    def add_volume_law(self, law, inputs, outputs, sign=-1.0):
        self._terms.append(VolumeLawTerm(self, law, list(inputs), list(outputs), sign))

    def add_diffusion_law(self, law, field, inputs=None):

        """Nonlinear diffusion of `field` with coefficient k(inputs) given by a pointwise law (default input: the field)."""

        self._terms.append(DiffusionLawTerm(self, law, field, list(inputs) if inputs else [field]))

    def add_gradient_law(self, law, inputs, outputs, sign=1.0, gauss_inputs=None):

        """Weak residual sign * integral (N s + grad(N) . F) with s, F a law of the values and gradients of the inputs.

        See GradientLawTerm for how the law's inputs and outputs are packed. gauss_inputs: known data at the Gauss points
        (nel, ngp, k), such as the radius, appended to the law's input.
        """

        self._terms.append(GradientLawTerm(self, law, list(inputs), list(outputs), sign, gauss_inputs))

    def add_term(self, term):

        """Any nonlinear term with contribution(x, tangent=True) -> (R, J), J = None if tangent is False; e.g. a
        physics-specific vectorized term."""

        self._terms.append(term)
        if hasattr(term, 'set_time'):
            self._timed_terms.append(term)

    def add_facet_law(self, law, facets, inputs, outputs, sign=1.0):
        self._terms.append(FacetLawTerm(self, law, facets, list(inputs), list(outputs), sign))

    def set_dirichlet(self, dofs, values):
        self.is_dirichlet[dofs] = True
        self.dirichlet_value[dofs] = values

    def add_traction(self, field, facets, t):

        """Traction t (force per unit area acting on the domain) on a vector field: b += boundary integral of t . v."""

        rows = self.layout.element_dofs(facets.nodes, field)
        self.add_vector(self.layout.scatter_vector(ops.facet_vector_source(facets, t), rows))

    def add_normal_pressure(self, field, facets, p):

        """Normal traction t = -p n (p a number or a function of the coordinates): a pressure pushing on the boundary."""

        self.add_traction(field, facets, -ops.at_facets(facets, p)[..., None] * facets.normals)

    # ----- boundary conditions on facets (any scalar field) -----

    def add_flux(self, field, facets, q):

        """Outgoing flux q (number, or a function of the field value) through the facets."""

        rows = self.layout.element_dofs(facets.nodes, field)

        if callable(q):
            law = cached_law(('flux', q), lambda: PointwiseLaw(lambda u: q(u[0])))
            self.add_facet_law(law, facets, [field], [field], sign=1.0)
        else:
            self.add_vector(-self.layout.scatter_vector(ops.facet_source(facets, q), rows))

    def add_robin(self, field, facets, h, ext):

        """Outgoing flux h (T - ext) through the facets; h is a number or a function of the field value."""

        rows = self.layout.element_dofs(facets.nodes, field)

        if callable(h):
            law = cached_law(('robin', h, ext), lambda: PointwiseLaw(lambda u: h(u[0]) * (u[0] - ext)))
            self.add_facet_law(law, facets, [field], [field], sign=1.0)
        else:
            self.add_matrix(self.layout.scatter_matrix(ops.facet_mass(facets, h), rows, rows))
            self.add_vector(self.layout.scatter_vector(ops.facet_source(facets, h * ext), rows))

    def add_boundary_conditions(self, mesh, facet_bcs=()):

        """Reads the conditions of the mesh nodes and the facet conditions of the physics.

        Node conditions: Dirichlet on any dimension; Newton and Neumann on a node (1D only, where
        the boundary facet is a point). Facet conditions: dicts with 'type', 'field', 'facets' and
        the values ('h' and 'var_ext' for Newton, 'flux' for Neumann, 'traction' for Traction, 'pressure' for
        NormalTraction).

        A Dirichlet value of a vector field is a sequence with one entry per component; None leaves that
        component free (a symmetry or slip wall fixes only the normal component).
        """

        layout, disc = self.layout, self.disc
        entries = []

        for node in mesh.NL:
            for field in layout.names:

                bc = node.BC.get(field) if node.BC else None

                if not bc:
                    continue

                if bc['type'] == 'Dirichlet':
                    dofs = layout.node_dofs(field, node.id)
                    if len(dofs) == 1:
                        self.set_dirichlet(dofs[0], bc['value'])
                        fixed = [(dofs[0], bc['value'])]
                    else:
                        values = list(bc['value'])
                        if len(values) != len(dofs):
                            raise ValueError(f"El campo '{field}' tiene {len(dofs)} componentes y la condicion "
                                             f"del nodo {node.id} da {len(values)}.")
                        fixed = [(dof, value) for dof, value in zip(dofs, values) if value is not None]
                        for dof, value in fixed:
                            self.set_dirichlet(dof, value)

                    if bc.get('time') is not None:
                        self._timed_dirichlet.append((np.array([d for d, _ in fixed], dtype=int),
                                                      np.array([v for _, v in fixed], dtype=float), bc['time']))

                elif disc.dim != 1:
                    raise ValueError("En 2D y 3D las BC Newton y Neumann se asignan a aristas o caras (addBC_*Edges).")

                else:
                    entries.append(dict(bc, field=field, facets=[(node.id,)]))

        for bc in facet_bcs:
            entries.append(dict(bc, field=bc.get('field', layout.names[0])))

        for entry in entries:

            facets = disc.facets(entry['facets'])
            before = self._b

            if entry['type'] == 'Newton':
                self.add_robin(entry['field'], facets, entry['h'], entry['var_ext'])
            elif entry['type'] == 'Neumann':
                self.add_flux(entry['field'], facets, entry['flux'])
            elif entry['type'] == 'Traction':
                self.add_traction(entry['field'], facets, entry['traction'])
            elif entry['type'] == 'NormalTraction':
                self.add_normal_pressure(entry['field'], facets, entry['pressure'])
            else:
                raise ValueError(f"Tipo de condicion de contorno desconocido: {entry['type']!r}.")

            if entry.get('time') is not None:
                self._timed_vectors.append((self._b - before, entry['time']))
                self._timed_factors.append(1.0)

    # ----- what the solvers use -----

    def _apply_dirichlet_matrix(self, A):

        free = (~self.is_dirichlet).astype(float)

        return (sp.diags(free) @ A + sp.diags(1.0 - free)).tocsr()

    def _assemble(self, x):

        R = self._A @ x - self._b
        J = self._A

        for term in self._terms:
            Rt, Jt = term.contribution(x)
            R = R + Rt
            J = J + Jt

        return J, R

    def linear(self, x):

        """(A, b) of the system. With nonlinear terms it is the Newton linearization at x: A = J, b = J x - R."""

        if self._terms:
            J, R = self._assemble(x)
            A, b = J, J @ x - R
        else:
            A, b = self._A, self._b

        A, b = self._restrict_matrix(A), self._restrict(b)
        if self._tie_offset is not None:
            b = b + self._tie_offset

        return self._apply_dirichlet_matrix(A), np.where(self.is_dirichlet, self.dirichlet_value, b)

    def residual_and_tangent(self, x):

        J, R = self._assemble(x)

        J, R = self._restrict_matrix(J), self._restrict(R, x)
        if self._tie_offset is not None:
            R = R - self._tie_offset
        R = np.where(self.is_dirichlet, x - self.dirichlet_value, R)

        return self._apply_dirichlet_matrix(J), R

    def residual(self, x):

        """R of residual_and_tangent(x) without assembling the tangent: several times cheaper."""

        R = self._A @ x - self._b

        for term in self._terms:
            R = R + term.contribution(x, tangent=False)[0]

        R = self._restrict(R, x)
        if self._tie_offset is not None:
            R = R - self._tie_offset

        return np.where(self.is_dirichlet, x - self.dirichlet_value, R)

    def mass(self):

        return self._M if self._restriction is None else (self._restriction @ self._M).tocsr()
