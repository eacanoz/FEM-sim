# Motion of the mesh of a domain that changes shape (free surface, moving boundary): the displacement of some boundary nodes is given and the
# interior follows it, with the topology unchanged. Nothing here depends on the physics: it works on a Mesh and returns coordinates, which
# Model.moveNodes then applies.
#
# Two ways of propagating the boundary displacement into the domain, both solved by finite elements on the mesh of the reference configuration (or on
# the current one, in steps), in the plane (2D, also the meridian plane of an axisymmetric problem) or in space, with any element of the code:
#
#   'laplace'   div(k grad u) = 0 on every component of the displacement u. Cheap; keeps the mesh valid for moderate motions.
#   'elastic'   pseudo-solid: linear isotropic elasticity (plane strain in 2D) with the displacement as unknown. Resists the shear of the
#               elements better than the Laplace, so it holds larger motions; the interior moves as a rigid body when the boundary does.
#
# In both the coefficient of an element is (mean size / size)^stiffening, so that the small elements, which are the ones that would invert
# first, move almost like rigid bodies and the large ones absorb the deformation (stiffening = 0: uniform).
#
# Boundary conditions by component of the displacement: `fix` holds nodes at a displacement (walls: all components 0; a symmetry plane: only the
# normal component 0, the nodes slide along it), and `move` takes the displacement of the nodes that are given, all or some components,
# measured from the reference configuration. A motion too large for the mesh is split in `steps` increments, each solved on the mesh as it stands
# (steps='auto' chooses them, and fails clearly when no increment keeps the mesh valid); smooth() relaxes the interior, rebase() restarts from the
# mesh as it stands, and element_quality() says which elements limit it.

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from Source.Pre_processing.Elements import ELEMENTS, element_type_of
from Source.Simulation.Discretization import outer_facets
from Source.logger_config import sim_logger


class MeshMotionError(RuntimeError):
    """The mesh cannot follow the motion without inverting elements."""


class MeshMotion:

    def __init__(self, mesh, method='elastic', stiffening=1.0, nu=0.3, min_quality=0.01):

        """mesh: the Mesh whose nodes move (2D or 3D, any element). method: 'laplace' or 'elastic'. stiffening: exponent of the (mean size
        / size) of the element that multiplies its stiffness. nu: Poisson ratio of the pseudo-solid (the modulus only scales).
        min_quality: smallest Jacobian ratio that steps='auto' accepts."""

        if method not in ('laplace', 'elastic'):
            raise ValueError("method debe ser 'laplace' o 'elastic'.")
        self.mesh = mesh
        self.method = method
        self.stiffening = float(stiffening)
        self.nu = float(nu)
        self.min_quality = float(min_quality)
        self.min_increment = 1.0 / 4096.0                          # steps='auto' gives up below this fraction of the motion
        self.last_steps = 0
        self.element = ELEMENTS[element_type_of(mesh)]
        self.dim = self.element.dim
        coords = np.array(mesh.coords, dtype=float)
        if coords.shape[1] > self.dim and np.any(coords[:, self.dim:] != 0.0):
            raise ValueError("MeshMotion no mueve superficies en el espacio: use una malla 2D o 3D.")
        self.reference = coords[:, :self.dim].copy()               # the configuration every displacement is measured from
        self.conn = np.array(mesh.conn, dtype=int)
        self.n_nodes = len(coords)
        self._fixed = np.zeros((self.n_nodes, self.dim), dtype=bool)   # node, component held by a constraint
        self._fixed_value = np.zeros((self.n_nodes, self.dim))
        self._points, self._weights = self.element.quadrature(self.element.default_order)
        self._N, self._dN = self.element.shape(self._points)
        self._cache = None                                         # factorization on the reference configuration

    # ----- constraints -----

    def fix(self, nodes, components=None, value=0.0):

        """Holds the displacement of the nodes at value (a number, or one per component), for the components (default: all)."""

        nodes = np.atleast_1d(np.asarray(nodes, dtype=int))
        components = list(range(self.dim)) if components is None else [int(c) for c in np.atleast_1d(components)]
        values = np.broadcast_to(np.asarray(value, dtype=float), (len(components),))
        for k, c in enumerate(components):
            self._fixed[nodes, c] = True
            self._fixed_value[nodes, c] = values[k]

    def fix_where(self, selector, components=None, value=0.0):

        """fix, for the nodes of the reference configuration where selector(coords (n, dim)) is True."""

        self.fix(np.flatnonzero(np.asarray(selector(self.reference), dtype=bool)), components, value)

    def release(self, nodes=None):

        """Removes the constraints of the nodes (all if None)."""

        if nodes is None:
            self._fixed[:] = False
        else:
            self._fixed[np.atleast_1d(np.asarray(nodes, dtype=int))] = False
        self._fixed_value[~self._fixed] = 0.0

    # ----- geometry and quality -----

    def _geometry(self, coords):

        """Gradients (nel, ngp, nne, dim), measure |detJ| w (nel, ngp) and signed detJ of the elements on the coordinates."""

        x = coords[self.conn]
        J = np.einsum('eka,gkb->egab', x, self._dN)
        detJ = np.linalg.det(J)
        invJ = np.linalg.inv(np.where(np.abs(detJ)[..., None, None] > 1e-300, J, np.eye(self.dim)))
        B = np.einsum('gkb,egba->egka', self._dN, invJ)
        return B, np.abs(detJ) * self._weights, detJ

    def quality(self, coords=None):

        """(smallest, mean) of the ratio of the Jacobian at the Gauss points to the mean of its element in the reference configuration, over
        all the elements, and the number of elements that are inverted (a point with the Jacobian of the opposite sign to the reference).
        A valid mesh has the smallest ratio above 0; below about 0.05 the elements are very distorted."""

        coords = self.reference if coords is None else np.asarray(coords, dtype=float)[:, :self.dim]
        _, _, ref = self._geometry(self.reference)
        _, _, now = self._geometry(coords)
        sign = np.sign(ref.mean(axis=1))[:, None]
        ratio = now * sign / np.abs(ref).mean(axis=1)[:, None]
        inverted = int(np.sum(np.any(ratio <= 0.0, axis=1)))
        return float(ratio.min()), float(ratio.mean()), inverted

    def _element_factor(self, w):
        size = w.sum(axis=1)
        return (size.mean() / size) ** self.stiffening

    # ----- assembly -----

    def _stiffness(self, coords, chunk=2000):

        """Global stiffness of the pseudo-solid (or of the Laplace operator) on the configuration coords, assembled `chunk` elements at a time: the
        element matrices are dense, nne * dim squared (81 x 81 in a hex27, 52 kB each), so all of them at once take gigabytes in a large 3D mesh."""

        K = None
        factor = self._factor_of_elements(coords)

        for first in range(0, len(self.conn), chunk):
            Kc = self._stiffness_block(coords, slice(first, first + chunk), factor)
            K = Kc if K is None else K + Kc

        return K

    def _stiffness_block(self, coords, block, factor):

        conn = self.conn[block]
        x = coords[conn]
        J = np.einsum('eka,gkb->egab', x, self._dN)
        detJ = np.linalg.det(J)
        invJ = np.linalg.inv(np.where(np.abs(detJ)[..., None, None] > 1e-300, J, np.eye(self.dim)))
        B = np.einsum('gkb,egba->egka', self._dN, invJ)
        w = np.abs(detJ) * self._weights
        factor = factor[block]
        nel, nne = conn.shape
        dim = self.dim

        if self.method == 'laplace':
            Ke = np.einsum('egka,egla,eg->ekl', B, B, w * factor[:, None])          # (nel, nne, nne), the same for every component
            full = np.zeros((nel, nne * dim, nne * dim))
            for c in range(dim):
                full[:, c::dim, c::dim] = Ke
            Ke = full
        else:
            lam, mu = self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu)), 1.0 / (2.0 * (1.0 + self.nu))   # lambda and mu for E = 1
            nstrain = 3 if dim == 2 else 6
            C = np.zeros((nstrain, nstrain))
            C[:dim, :dim] = lam
            C[np.arange(dim), np.arange(dim)] += 2.0 * mu
            C[np.arange(dim, nstrain), np.arange(dim, nstrain)] = mu
            Bv = np.zeros((nel, B.shape[1], nstrain, nne * dim))
            for a in range(dim):
                Bv[:, :, a, a::dim] = B[..., a]                                      # eps_aa = d u_a / d x_a
            pairs = [(0, 1)] if dim == 2 else [(0, 1), (0, 2), (1, 2)]
            for k, (a, b) in enumerate(pairs, start=dim):                            # engineering shear: d u_a / d x_b + d u_b / d x_a
                Bv[:, :, k, a::dim] = B[..., b]
                Bv[:, :, k, b::dim] = B[..., a]
            Ke = np.einsum('egsi,st,egtj,eg->eij', Bv, C, Bv, w * factor[:, None])

        dofs = (conn[:, :, None] * dim + np.arange(dim)).reshape(nel, nne * dim)
        rows = np.repeat(dofs, nne * dim, axis=1).ravel()
        cols = np.tile(dofs, (1, nne * dim)).ravel()
        n = self.n_nodes * dim

        return sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))

    def _factor_of_elements(self, coords):

        """The stiffening factor of every element, from the sizes of all of them (the mean over the whole mesh)."""

        J = np.einsum('eka,gkb->egab', coords[self.conn], self._dN)           # only the Jacobians: the gradients are made block by block
        return self._element_factor(np.abs(np.linalg.det(J)) * self._weights)

    def _factor(self, coords, held):

        """(free dofs, held dofs, K_free,held, LU of K_free,free) for the held mask, on the configuration coords."""

        K = self._stiffness(coords)
        hold = held.ravel()
        free, fixed = np.flatnonzero(~hold), np.flatnonzero(hold)
        Kf = K[free]
        return free, fixed, Kf[:, fixed], (spla.splu(Kf[:, free].tocsc()) if len(free) else None)

    def _solve(self, coords, held, value, reference=False):

        """The increment of the displacement (n_nodes, dim) with the components in `held` (bool mask) at `value`, on the configuration coords.
        On the reference configuration the factorization is kept for the next call with the same held components (the free surface moves
        the same nodes at every iteration, with other values)."""

        if reference:
            key = held.tobytes()
            if self._cache is None or self._cache[0] != key:
                self._cache = (key, self._factor(coords, held))
            free, fixed, Kfc, lu = self._cache[1]
        else:
            free, fixed, Kfc, lu = self._factor(coords, held)
        u = np.where(held, value, 0.0).ravel()
        if len(free):
            u[free] = lu.solve(-(Kfc @ u[fixed]))
        return u.reshape(-1, self.dim)

    # ----- motion -----

    def displacement(self, nodes=None, values=None, components=None, steps=1, min_quality=None):

        """The displacement (n_nodes, dim) of every node from the reference configuration, when `nodes` take `values` ((n,) or (n, k) for the k
        `components`, default all) in addition to the constraints of `fix`.

        steps: an integer splits the motion in that many equal increments, each solved on the mesh as it stands (a warning if one inverts
        elements). 'auto': one increment if the mesh stays valid, else halves the increment until it does and grows it again afterwards; a mesh
        that cannot be moved raises MeshMotionError. In 'auto' the mesh is valid while no element is inverted and the smallest Jacobian ratio
        of quality() stays above min_quality (default: that of the object, 0.01)."""

        held = self._fixed.copy()
        target = self._fixed_value.copy()
        if nodes is not None:
            nodes = np.atleast_1d(np.asarray(nodes, dtype=int))
            components = list(range(self.dim)) if components is None else [int(c) for c in np.atleast_1d(components)]
            values = np.asarray(values, dtype=float).reshape(len(nodes), len(components))
            for k, c in enumerate(components):
                held[nodes, c] = True
                target[nodes, c] = values[:, k]

        if isinstance(steps, str):
            if steps != 'auto':
                raise ValueError("steps es un entero o 'auto'.")
            return self._adaptive(held, target, self.min_quality if min_quality is None else float(min_quality))

        steps = max(int(steps), 1)
        coords = self.reference.copy()
        for k in range(1, steps + 1):
            goal = target * (k / steps)                                  # where the held components must be after this increment
            now = coords - self.reference
            increment = self._solve(coords, held, np.where(held, goal - now, 0.0), reference=(k == 1))
            coords = coords + increment
            if steps > 1:
                low, mean, bad = self.quality(coords)
                if bad:
                    sim_logger.warning(f"MeshMotion: {bad} elementos invertidos en el incremento {k} de {steps}; use mas incrementos o steps='auto'.")
        return coords - self.reference

    def _adaptive(self, held, target, min_quality):

        """Increments of the motion that adapt to the mesh: the largest fraction of what is left that keeps it valid."""

        coords = self.reference.copy()
        done, step = 0.0, 1.0
        previous = self.quality(coords)[0]                         # the quality the mesh starts with (not 1: the elements are not parallelograms)
        self.last_steps = 0
        while done < 1.0 - 1e-12:
            step = min(step, 1.0 - done)
            goal = target * (done + step)
            increment = self._solve(coords, held, np.where(held, goal - (coords - self.reference), 0.0), reference=(done == 0.0))
            trial = coords + increment
            low, mean, bad = self.quality(trial)
            if bad == 0 and low > min_quality and low >= 0.7 * previous:        # no increment may take away more than 30 % of the quality
                coords, done = trial, done + step
                self.last_steps += 1
                step *= 1.5 if low >= 0.9 * previous else 1.0                   # and it grows only where the mesh hardly notices it
                previous = low
            else:
                step *= 0.5
                if step < self.min_increment:
                    raise MeshMotionError(f"La malla no admite el movimiento: con el {done:.1%} hecho, un incremento de {2 * step:.1e} deja "
                                          f"{bad} elementos invertidos y razon minima del jacobiano {low:.3f}; hace falta remallar o cambiar de metodo.")
        return coords - self.reference

    def move(self, nodes=None, values=None, components=None, steps=1, min_quality=None):

        """The coordinates (n_nodes, dim) of the mesh after the displacement of `displacement`, for Model.moveNodes (or the mesh)."""

        return self.reference + self.displacement(nodes, values, components, steps, min_quality)

    def rebase(self, coords=None):

        """Takes the configuration coords (default: the mesh as it stands) as the new reference: the next displacements are measured from it and
        the quality against its elements. The constraints stay; they hold displacements, so their values are relative to the new reference."""

        coords = np.array(self.mesh.coords if coords is None else coords, dtype=float)[:, :self.dim]
        self.reference = coords.copy()
        self._cache = None

    # ----- smoothing -----

    def smooth(self, coords=None, iterations=10, relax=0.7):

        """Laplacian smoothing of the interior: every free vertex moves towards the mean of the vertices that share an element with it, by
        relax, `iterations` times; the nodes of the boundary of the mesh and the components held by `fix` stay, and the midside nodes of a quadratic
        element are placed on the edges again (those on the boundary stay). An iteration that lowers the smallest Jacobian ratio is halved, and
        dropped if it still does. Returns the coordinates (n_nodes, dim); the reference does not change (rebase to adopt them)."""

        x = np.array(self.mesh.coords if coords is None else coords, dtype=float)[:, :self.dim]
        mids = [(int(node), weights) for node, weights in self.element.linear_subspace]
        corner = np.array([k for k in range(self.element.n_nodes) if k not in {m for m, _ in mids}], dtype=int)
        edges = np.array([(a, b) for a in corner for b in corner if a != b])
        pairs = np.unique(np.column_stack([self.conn[:, edges[:, 0]].ravel(), self.conn[:, edges[:, 1]].ravel()]), axis=0)
        n = self.n_nodes
        neighbours = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        degree = np.asarray(neighbours.sum(axis=1)).ravel()

        boundary_node = np.zeros(n, dtype=bool)
        for _, nodes in outer_facets(self.conn, self.element):
            boundary_node[list(nodes)] = True
        vertex = np.zeros(n, dtype=bool)
        vertex[np.unique(self.conn[:, corner])] = True
        movable = ~self._fixed & ~boundary_node[:, None] & vertex[:, None]
        held_node = self._fixed.any(axis=1)

        def settle(y):                                               # midside nodes back on the straight edges, except on the boundary
            for local, weights in mids:
                ids = self.conn[:, local]
                keep = ~boundary_node[ids] & ~held_node[ids]
                point = sum(w * y[self.conn[:, c]] for c, w in weights)
                y[ids[keep]] = point[keep]
            return y

        low = self.quality(x)[0]
        for _ in range(int(iterations)):
            mean = (neighbours @ x) / np.where(degree > 0, degree, 1.0)[:, None]
            step = relax
            for _ in range(4):
                y = x.copy()
                y[movable] = (x + step * (mean - x))[movable]
                y = settle(y)
                new_low, _, bad = self.quality(y)
                if bad == 0 and new_low >= low - 1e-12:
                    x, low = y, new_low
                    break
                step *= 0.5
            else:
                break
        return x

    def shape_quality(self, coords=None):

        """The shape of the elements on coords (default the reference): {'scaled_jacobian', 'aspect_ratio'} of every element (see
        Source/Pre_processing/Quality.py). quality() says how much the volumes changed; this says whether the angles and the proportions are still
        good: an affine shear keeps the first at 1 and closes the second."""

        from Source.Pre_processing.Quality import shape_quality
        return shape_quality(self.mesh, self.reference if coords is None else coords)

    def element_quality(self, coords=None):

        """The smallest Jacobian ratio of every element (nel,), as in quality(): to find the elements that limit the motion (remeshing)."""

        coords = self.reference if coords is None else np.asarray(coords, dtype=float)[:, :self.dim]
        _, _, ref = self._geometry(self.reference)
        _, _, now = self._geometry(coords)
        return (now * np.sign(ref.mean(axis=1))[:, None] / np.abs(ref).mean(axis=1)[:, None]).min(axis=1)
