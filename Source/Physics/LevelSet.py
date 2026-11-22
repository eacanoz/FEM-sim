# Conservative level set (Olsson & Kreiss 2005) to carry the interface between two phases on a fixed mesh. It is an auxiliary, not a physics
# (no part_name, not in psc): it owns its Discretization and advances a nodal field phi in [0, 1] with a velocity that the caller gives at every
# step (a given field, or the velocity of a flow model), so the same object serves the validation with prescribed motions and the filling of a mold.
#
#   phi = 1 in the phase of interest (the melt), phi = 0 in the other (the air), the interface is phi = 1/2, and across it
#   phi = 1 / (1 + exp(d / eps)),   d the signed distance, positive in the phase 1 side (see set_signed_distance),   eps ~ h / 2 the thickness.
#
# Transport, d phi / dt + u . grad phi = 0 (u divergence free), by Crank-Nicolson with SUPG (ops.supg_terms: the mass of the stabilization makes
# it consistent in time). Reinitialization (conservative: it keeps the integral of phi), pseudo-time tau, with the normal n = grad phi / |grad phi|
# (pointing to increasing phi, that is, inside the phase 1):
#
#   d phi / d tau + div(phi (1 - phi) n) = eps div((grad phi . n) n)
#
# whose steady state is exactly the profile above: the compression and the diffusion across the interface balance. In weak form, with the zero flux
# of the walls and Heun's method in tau, the integral of phi is conserved to rounding. The normal is the L2 projection of grad phi (a continuous
# field), normalized: grad phi of a linear element jumps across its edges.
#
# Not here (M2, see docs/PLAN_MULTIFASE.md): the properties rho(phi), mu(phi) and the surface tension. The diagnostics volume(), interface_length(),
# normal(), curvature() and delta() are what they and the filling of a mold (M4) use.

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import Source.Simulation.Operators as ops
from Source.Simulation.Discretization import Discretization


class LevelSet:

    def __init__(self, mesh, epsilon=None, axisymmetric=False, order=None, tangential_diffusion=None):

        """mesh: the mesh of the study. epsilon: thickness of the interface (default: half the mean element size). axisymmetric: integrals with r
        (x = r), for volume() and interface_length(); curvature() is planar only."""

        self.mesh = mesh
        self.disc = Discretization(mesh, order=order, axisymmetric=axisymmetric)
        disc = self.disc
        self.n = disc.n_nodes
        self.dim = disc.dim
        self.h = ops.element_size(disc)                       # (nel,)
        self.epsilon = float(epsilon) if epsilon is not None else 0.5 * float(self.h.mean())
        self.phi = np.zeros(self.n)
        self.M = self._assemble(ops.mass(disc, 1.0))
        self._mass_lu = spla.splu(self.M.tocsc())
        self.tangential_diffusion = (0.0 if disc.dim == 2 else 1.0) if tangential_diffusion is None else float(tangential_diffusion)   # beta of reinitialize

    # ----- helpers -----

    def _assemble(self, Ke):

        conn = self.disc.conn
        nne = conn.shape[1]
        rows = np.broadcast_to(conn[:, :, None], (len(conn), nne, nne))
        cols = np.broadcast_to(conn[:, None, :], (len(conn), nne, nne))
        return sp.csr_matrix((Ke.ravel(), (rows.ravel(), cols.ravel())), shape=(self.n, self.n))

    def _scatter(self, fe):

        out = np.zeros(self.n)
        np.add.at(out, self.disc.conn.ravel(), fe.ravel())
        return out

    def _gauss_velocity(self, velocity):

        """Nodal (n, dim) or Gauss-point (nel, ngp, dim) velocity to the Gauss points."""

        v = np.asarray(velocity, dtype=float)
        return self.disc.interpolate(v) if v.ndim == 2 else v

    # ----- the field -----

    def set_signed_distance(self, d):

        """Sets phi from the signed distance d to the interface, positive in the phase 1: an array at the nodes, or a function d(x, y[, z]).
        It need not be exact (a union with min, a box): only its zero set and sign matter, the profile is that of the steady reinitialization."""

        if callable(d):
            d = d(*self.disc.node_xy.T)
        d = np.asarray(d, dtype=float)
        self.phi = 1.0 / (1.0 + np.exp(-np.clip(d / self.epsilon, -700.0, 700.0)))

    def set_field(self, phi):
        self.phi = np.array(phi, dtype=float)

    def signed_distance(self, phi=None):

        """Distance to the interface from the profile (exact where the profile is the steady one): eps ln(phi / (1 - phi)), clipped."""

        phi = np.clip(self.phi if phi is None else phi, 1e-12, 1.0 - 1e-12)
        return self.epsilon * np.log(phi / (1.0 - phi))

    # ----- diagnostics -----

    def volume(self, phi=None):

        """Integral of phi (area in 2D; with axisymmetric, per radian of revolution: multiply by 2 pi)."""

        phi = self.phi if phi is None else phi
        return float(np.einsum('eg,eg->', self.disc.detJw, self.disc.interpolate(phi)))

    def interface_length(self, phi=None):

        """Integral of |grad phi|: the length (area in 3D) of the interface, since the profile rises by 1 across it."""

        phi = self.phi if phi is None else phi
        return float(np.einsum('eg,eg->', self.disc.detJw, np.linalg.norm(self.disc.gradient(phi), axis=-1)))

    def thickness(self, phi=None):

        """Mean thickness of the profile: integral of phi (1 - phi) over the interface length; eps for the steady profile."""

        phi = self.phi if phi is None else phi
        p = self.disc.interpolate(phi)
        return float(np.einsum('eg,eg->', self.disc.detJw, p * (1.0 - p))) / self.interface_length(phi)

    def delta(self, phi=None):

        """Nodal smoothed delta of the interface, |grad phi| (integral across it is 1)."""

        phi = self.phi if phi is None else phi
        return self.disc.project(np.linalg.norm(self.disc.gradient(phi), axis=-1))

    def normal(self, phi=None):

        """Unit normal at the nodes (n, dim) towards increasing phi (inside the phase 1; the outward normal of the phase 1 is minus this one).
        Zero where phi is uniform."""

        phi = self.phi if phi is None else phi
        g = self.disc.project(self.disc.gradient(phi))
        size = np.linalg.norm(g, axis=1, keepdims=True)
        floor = 1e-8 / float(self.h.max())
        return np.where(size > floor, g / np.maximum(size, floor), 0.0)

    def curvature(self, phi=None):

        """Nodal curvature of the interface, positive for a phase 1 that is convex (a drop: 1 / R, 2D): kappa = div(n_out), n_out = -normal.
        Planar only; meaningful near the interface (weight it with delta())."""

        if self.disc.axisymmetric:
            raise NotImplementedError("LevelSet.curvature: solo plano (el termino de aro del axisimetrico no esta).")
        n_out = -self.normal(phi)
        gradients = self.disc.gradient(n_out)                      # (nel, ngp, dim, dim): d n_a / d x_b
        return self.disc.project(np.einsum('egaa->eg', gradients))

    # ----- transport -----

    def advance(self, velocity, dt, theta=0.5, fixed=None, conservative=False):

        """One step of Crank-Nicolson (theta = 1/2) or implicit Euler (1) with SUPG. velocity: nodal (n, dim) or at the Gauss points
        (nel, ngp, dim), at the middle of the step. fixed: (nodes, values) held at those values (an inflow); elsewhere the natural condition
        (outflow free, walls with u . n = 0 need nothing). conservative: the conservative form d phi / dt + div(u phi) = 0, with the term phi div u that
        a velocity of the finite elements (weakly divergence free: equal-order with PSPG) does not cancel: the integral of phi then changes only with
        the flux through the boundary. The default is the advective form, exact for a solenoidal velocity given at the nodes."""

        disc = self.disc
        v = self._gauss_velocity(velocity)
        tau = ops.supg_tau(disc, 1.0, v)
        K, Ms, _ = ops.supg_terms(disc, 1.0, v, tau, m=1.0)
        Ke = ops.convection(disc, 1.0, v) + K
        if conservative:
            div = np.einsum('egaa->eg', disc.gradient(np.asarray(velocity, dtype=float))) if np.ndim(velocity) == 2 else None
            if div is None:
                raise ValueError("conservative: la velocidad debe darse en los nodos.")
            if disc.axisymmetric:
                div = div + v[..., 0] / np.maximum(disc.radius, 1e-300)
            Ke = Ke + np.einsum('eg,gi,gj,eg->eij', disc.detJw, disc.N, disc.N, div)
            Ke = Ke + np.einsum('eg,egi,gj,eg->eij', disc.detJw * tau, np.einsum('egia,ega->egi', disc.B, v), disc.N, div)
        A = self._assemble(Ke)
        Mt = self.M + self._assemble(Ms)

        lhs = (Mt + theta * dt * A).tocsr()
        rhs = (Mt - (1.0 - theta) * dt * A) @ self.phi

        if fixed is not None:
            nodes, values = fixed
            keep = np.ones(self.n)
            keep[nodes] = 0.0
            held = np.zeros(self.n)
            held[nodes] = values
            lhs = (sp.diags(keep) @ lhs + sp.diags(1.0 - keep)).tocsc()
            rhs = keep * rhs + held
        self.phi = spla.spsolve(lhs.tocsc(), rhs)

    def reinitialize(self, steps=2, dtau=None, epsilon=None, clip=False):

        """Steps of the conservative reinitialization (Heun in pseudo-time) that restore the profile of thickness eps without moving the
        interface much and keeping the integral of phi. In 3D the compression amplified the rounding noise of the transverse modes of the interface (1e-15
        to 1e-2 in ten steps of a filling) when the profile was thicker than the steady one: the flux phi (1 - phi) n of a perturbed flat interface moves it like an
        anti-diffusion, in proportion to the excess thickness. The diffusion of the equation acts only along the normal; tangential_diffusion = beta adds beta times
        its tangential part, eps (grad phi - (grad phi . n) n): beta = 1 is the isotropic diffusion of the original scheme (Olsson & Kreiss 2005), which stabilizes those modes and
        smooths the interface by its curvature (a small shrinkage of a bump); 0 is the one of 2007. Default: 0 in 2D, 1 in 3D. clip=True first clips phi to [0, 1], which is not conservative: the tails of the transport (undershoots of 1 to 4 %) add up to a large mass over a long march (+9 % in a revolution of Zalesak); the default leaves them."""

        disc = self.disc
        eps = self.epsilon if epsilon is None else float(epsilon)
        dtau = 0.2 * float(self.h.min()) / (1.0 + self.tangential_diffusion) if dtau is None else float(dtau)     # the explicit diffusion of beta > 0 needs half of it
        phi = np.clip(self.phi, 0.0, 1.0) if clip else self.phi.copy()

        def rate(p, n_gauss):
            pg = disc.interpolate(p)
            g = disc.gradient(p)
            normal_part = np.einsum('ega,ega->eg', g, n_gauss)[..., None] * n_gauss
            pc = np.clip(pg, 0.0, 1.0)                              # phi (1 - phi) of the overshoots of the transport (phi = 1.04) is negative and, with a normal that is a unit vector of noise where phi is flat, drove the transverse modes
            flux = (pc * (1.0 - pc))[..., None] * n_gauss - eps * (normal_part + beta * (g - normal_part))
            rhs = self._scatter(np.einsum('eg,egia,ega->ei', disc.detJw, disc.B, flux))
            return self._mass_lu.solve(rhs)

        n_nodes = self.normal(phi)
        n_gauss = disc.interpolate(n_nodes)                        # frozen over the whole reinitialization (Olsson & Kreiss)
        beta = self.tangential_diffusion
        for _ in range(steps):
            k1 = rate(phi, n_gauss)
            k2 = rate(phi + dtau * k1, n_gauss)
            phi = phi + 0.5 * dtau * (k1 + k2)

        self.phi = phi

    def wall_average(self, edges, free_nodes=()):

        """Wetting of a no-slip wall (edges: its boundary facets) for the PHASE THAT THE FLOW SEES: the nodes of the wall take the mean of their neighbors off the
        wall (nodes that share an element), a zero normal gradient. On the wall u = 0, so the transport cannot change phi there and the melt would never wet it:
        a layer of air-like cells along the wall that lubricates the flow (the pressure gradient came out 15 % low). The level set itself is left alone:
        setting those values in it creates melt (the volume went 17 % off); correcting that with a uniform shift of the interface, or tying them
        inside the system (phi = P x, test functions P^T v; retried after the fix of the reinitialization) kept the mass but left a stagnant layer of the two rows next to the wall (an air layer along the wall; the pressure
        gradient 25 % off). The price of leaving it alone is that the melt of the wall nodes is not counted in the integral of phi: the front of the flow is
        ahead of the one that the volume gives by about the share of the wall nodes (h / H, first order: +8 % in the speed with 10 elements across, +5 % with 20). free_nodes: nodes that are never tied (the gate). Returns (nodes, W) for apply_wall_average."""

        facets = self.disc.facets([tuple(e) for e in edges])
        nodes = np.setdiff1d(np.unique(facets.nodes.ravel()), np.asarray(free_nodes, dtype=int))
        wall = np.zeros(self.n, dtype=bool)
        wall[nodes] = True
        position = {int(n): k for k, n in enumerate(nodes)}
        rows, cols = [], []
        for element in self.disc.conn:
            inside = element[~wall[element]]
            for n in element[wall[element]]:
                rows.extend([position[int(n)]] * len(inside))
                cols.extend(inside)
        W = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(nodes), self.n))      # repeated pairs add: weight = multiplicity
        W = sp.diags(1.0 / np.maximum(np.asarray(W.sum(axis=1)).ravel(), 1e-300)) @ W
        return nodes, W

    @staticmethod
    def apply_wall_average(wall, phi):

        """phi with the wall nodes at the mean of their neighbors (a copy); wall is what wall_average returned."""

        nodes, W = wall
        phi = np.array(phi, dtype=float)
        phi[nodes] = W @ phi
        return phi

    def march(self, velocity, dt, n_steps, t0=0.0, reinit_every=1, reinit_steps=2, theta=0.5, fixed=None, on_step=None, clip=False):

        """n_steps of dt. velocity: an array, or a function of the time at the middle of the step, velocity(t) -> array. Reinitializes every
        reinit_every steps (0: never). on_step(k, t, levelset) is called after each step (a True return stops). Returns [(t, volume)] of every step."""

        history = [(t0, self.volume())]
        for k in range(1, n_steps + 1):
            t = t0 + (k - 0.5) * dt
            self.advance(velocity(t) if callable(velocity) else velocity, dt, theta=theta, fixed=fixed)
            if reinit_every and k % reinit_every == 0:
                self.reinitialize(steps=reinit_steps, clip=clip)
            history.append((t0 + k * dt, self.volume()))
            if on_step is not None and on_step(k, t0 + k * dt, self):
                break
        return history
