# Linear elastostatics of a 3D solid with an initial strain (eigenstrain): the core of the warpage of an injection molded part. The part, cooled
# and ejected, is a stress-free body in which every point wants to shrink by its own strain eps*(x) (the contraction of the melt that froze at a
# different temperature and pressure, anisotropic where the fibres lie); the strains that the body cannot all have at once give the residual
# stresses, and the displacement that results is the warpage.
#
#     div sigma = 0,    sigma = C (eps(u) - eps*),    eps(u) = sym grad u,
#
# solved on any 3D mesh of the library (tet4, tet10, hex8, hex27; a bending plate needs the quadratic ones: linear tetrahedra and hexahedra lock)
# with the stiffness C a 6 x 6 matrix in Voigt order (xx, yy, zz, xy, xz, yz; engineering shears) that may change from element to element or point to point
# (the orientation of the fibres changes it), and eps* the same six components. The unknowns are ordered by node, then component
# (u_x, u_y, u_z of node 0, ...). A free body is held by the rigid modes: no displacement of its centroid and no rotation about it
# (Lagrange multipliers: the loads of an eigenstrain are self-equilibrated, so nothing reacts). SI units.

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from Source.Simulation.Discretization import Discretization


def isotropic_stiffness(E, nu):

    """The 6 x 6 stiffness (Voigt order, engineering shears) of an isotropic material."""

    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[0, 0] = C[1, 1] = C[2, 2] = lam + 2.0 * mu
    C[3, 3] = C[4, 4] = C[5, 5] = mu
    return C


def isotropic_strain(e):

    """The eigenstrain of an isotropic contraction (or expansion) e: e in the three diagonal components."""

    return np.array([e, e, e, 0.0, 0.0, 0.0])


def von_mises(sigma):

    """Von Mises stress of stresses (..., 6) in Voigt order."""

    s = np.asarray(sigma, dtype=float)
    return np.sqrt(0.5 * ((s[..., 0] - s[..., 1]) ** 2 + (s[..., 1] - s[..., 2]) ** 2 + (s[..., 2] - s[..., 0]) ** 2)
                   + 3.0 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2))


class Elasticity:

    """The solid on `mesh` (3D): stiffness C (6, 6), or (nel, 6, 6) per element, or E and nu for an isotropic one. set_eigenstrain, fix, solve."""

    def __init__(self, mesh, C=None, E=None, nu=None):
        self.mesh = mesh
        self.disc = Discretization(mesh)
        d = self.disc
        if d.dim != 3 or d.manifold:
            raise ValueError("Elasticity necesita una malla 3D de volumen (tet4, tet10, hex8 o hex27).")
        self.n = d.n_nodes
        self.nel, self.ngp = d.detJw.shape
        self.nne = d.conn.shape[1]
        if C is None:
            if E is None or nu is None:
                raise ValueError("Elasticity: dar la rigidez C (6x6) o E y nu.")
            C = isotropic_stiffness(E, nu)
        self.C = self._stiffness_array(C)
        self.dofs = (3 * d.conn[:, :, None] + np.arange(3)).reshape(self.nel, 3 * self.nne)       # node-major
        self.Bm = self._strain_matrix()
        self.eps_star = np.zeros((self.nel, self.ngp, 6))
        self._fixed = {}
        self._K = None
        self.u = None

    # ----- the matrices -----

    def _strain_matrix(self):

        """B (nel, ngp, 6, 3 nne): the strains (xx, yy, zz, gamma_xy, gamma_xz, gamma_yz) of the nodal displacements."""

        G = self.disc.B                                                            # (nel, ngp, nne, 3)
        B = np.zeros((self.nel, self.ngp, 6, 3 * self.nne))
        for a in range(3):
            B[:, :, a, a::3] = G[..., a]
        B[:, :, 3, 0::3] = G[..., 1]; B[:, :, 3, 1::3] = G[..., 0]
        B[:, :, 4, 0::3] = G[..., 2]; B[:, :, 4, 2::3] = G[..., 0]
        B[:, :, 5, 1::3] = G[..., 2]; B[:, :, 5, 2::3] = G[..., 1]
        return B

    def stiffness(self):
        if self._K is None:
            w = self.disc.detJw
            Ke = np.einsum('eg,egai,egab,egbj->eij', w, self.Bm, self.C, self.Bm, optimize=True)
            rows = np.repeat(self.dofs, 3 * self.nne, axis=1).ravel()
            cols = np.tile(self.dofs, (1, 3 * self.nne)).ravel()
            self._K = sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(3 * self.n, 3 * self.n))
        return self._K

    def _stiffness_array(self, C):

        """The stiffness as (nel, ngp, 6, 6): from (6, 6), per element (nel, 6, 6) or per Gauss point (nel, ngp, 6, 6)."""

        C = np.asarray(C, dtype=float)
        if C.shape == (6, 6):
            return np.broadcast_to(C, (self.nel, self.ngp, 6, 6))
        if C.shape == (self.nel, 6, 6):
            return np.broadcast_to(C[:, None], (self.nel, self.ngp, 6, 6))
        if C.shape == (self.nel, self.ngp, 6, 6):
            return C
        raise ValueError("La rigidez debe ser (6, 6), (nel, 6, 6) o (nel, ngp, 6, 6).")

    def set_stiffness(self, C):

        """Changes the stiffness: (6, 6), per element (nel, 6, 6) or per Gauss point (nel, ngp, 6, 6) (the matrix of the system is built again)."""

        self.C = self._stiffness_array(C)
        self._K = None
        self.u = None

    # ----- the eigenstrain -----

    def set_eigenstrain(self, eps, at='auto'):

        """The initial strain eps* (6 components in Voigt order, engineering shears): a constant (6,), a function f(x, y, z) -> (..., 6), values per
        element (nel, 6), per Gauss point (nel, ngp, 6) or per node (n, 6), interpolated. `at` ('auto', 'element', 'gauss', 'nodes') settles an
        ambiguity when the number of elements equals that of nodes."""

        d = self.disc
        if callable(eps):
            x = d.x_gp
            out = np.asarray(eps(x[..., 0], x[..., 1], x[..., 2]), dtype=float)
            eps = np.broadcast_to(out, (self.nel, self.ngp, 6))
        else:
            eps = np.asarray(eps, dtype=float)
        if eps.shape == (6,):
            eps = np.broadcast_to(eps, (self.nel, self.ngp, 6))
        elif eps.shape == (self.nel, self.ngp, 6) and at in ('auto', 'gauss'):
            pass
        elif eps.ndim == 2 and eps.shape[1] == 6:
            if at == 'element' or (at == 'auto' and eps.shape[0] == self.nel and eps.shape[0] != self.n):
                eps = np.broadcast_to(eps[:, None, :], (self.nel, self.ngp, 6))
            elif at == 'nodes' or (at == 'auto' and eps.shape[0] == self.n and eps.shape[0] != self.nel):
                eps = np.einsum('gk,ekc->egc', d.N, eps[d.conn])
            else:
                raise ValueError("Ambiguo: hay tantos elementos como nodos; indique at='element' o at='nodes'.")
        else:
            raise ValueError(f"Deformacion inicial con forma {eps.shape}: se esperaba (6,), (nel, 6), (n, 6) o (nel, ngp, 6).")
        self.eps_star = np.array(eps)
        self.u = None

    def load(self):

        """The load vector of the eigenstrain, integral B^T C eps*."""

        w = self.disc.detJw
        fe = np.einsum('eg,egai,egab,egb->ei', w, self.Bm, self.C, self.eps_star, optimize=True)
        f = np.zeros(3 * self.n)
        np.add.at(f, self.dofs.ravel(), fe.ravel())
        return f

    # ----- the constraints -----

    def fix(self, nodes, components=(0, 1, 2), value=0.0):

        """Prescribes u[component] = value at the nodes (an index array, or a boolean mask over the nodes)."""

        nodes = np.atleast_1d(np.asarray(nodes))
        if nodes.dtype == bool:
            nodes = np.flatnonzero(nodes)
        for c in np.atleast_1d(components):
            for node in nodes:
                self._fixed[3 * int(node) + int(c)] = float(value)
        self.u = None

    def fix_where(self, selector, components=(0, 1, 2), value=0.0):

        """fix at the nodes whose coordinates satisfy selector(x, y, z) -> bool array."""

        X = self.disc.node_xy
        self.fix(np.asarray(selector(X[:, 0], X[:, 1], X[:, 2]), dtype=bool), components, value)

    def _rigid_constraints(self):
        X = self.disc.node_xy
        centre = X.mean(axis=0)
        R = np.zeros((6, 3 * self.n))
        for a in range(3):
            R[a, a::3] = 1.0 / self.n
        r = X - centre
        scale = 1.0 / (self.n * max(float(np.mean(np.linalg.norm(r, axis=1))), 1e-300))
        R[3, 1::3], R[3, 2::3] = -r[:, 2] * scale, r[:, 1] * scale                  # rotation about x: u . (e_x x r)
        R[4, 0::3], R[4, 2::3] = r[:, 2] * scale, -r[:, 0] * scale
        R[5, 0::3], R[5, 1::3] = -r[:, 1] * scale, r[:, 0] * scale
        return sp.csr_matrix(R)

    # ----- the solution -----

    def solve(self, f=None):

        """Solves K u = f (the load of the eigenstrain by default). With prescribed displacements, by elimination; without any, the body is free
        and the rigid modes are removed. Sets and returns u (n, 3)."""

        import pypardiso
        K = self.stiffness()
        f = self.load() if f is None else np.asarray(f, dtype=float)
        N = 3 * self.n
        if self._fixed:
            fixed = np.array(sorted(self._fixed))
            values = np.array([self._fixed[i] for i in fixed])
            free = np.setdiff1d(np.arange(N), fixed)
            u = np.zeros(N)
            u[fixed] = values
            rhs = f[free] - K[free][:, fixed] @ values
            u[free] = pypardiso.spsolve(K[free][:, free].tocsc(), rhs)
        else:
            R = self._rigid_constraints()
            A = sp.bmat([[K, R.T], [R, None]], format='csc')
            u = pypardiso.spsolve(A, np.concatenate([f, np.zeros(6)]))[:N]
        self.u = u.reshape(self.n, 3)
        return self.u

    # ----- the results -----

    def strain(self, u=None):

        """Total strains at the Gauss points (nel, ngp, 6) of the displacement u (default the last solution)."""

        u = self.u if u is None else u
        ue = np.asarray(u).reshape(-1)[self.dofs]
        return np.einsum('egai,ei->ega', self.Bm, ue)

    def stress(self, u=None):

        """Stresses C (eps - eps*) at the Gauss points (nel, ngp, 6)."""

        return np.einsum('egab,egb->ega', self.C, self.strain(u) - self.eps_star)

    def nodal(self, values):

        """Gauss-point values (nel, ngp, ...) to the nodes (the projection of the discretization)."""

        return self.disc.project(values)

    def energy(self, u=None):

        """Elastic strain energy 1/2 integral (eps - eps*) : C : (eps - eps*) [J]."""

        e = self.strain(u) - self.eps_star
        return 0.5 * float(np.einsum('eg,ega,egab,egb->', self.disc.detJw, e, self.C, e))
