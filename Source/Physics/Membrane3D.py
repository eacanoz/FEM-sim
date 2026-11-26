# The membrane of the blow molding in 3D (stage S5 of docs/PLAN_SOPLADO.md): the same wall as ViscoelasticMembrane (Membrane.py), on a surface
# mesh of triangles (3 or 6 nodes) whose unknowns are the current positions (x, y, z) of the nodes, so that it needs no axis of symmetry: molds
# of any section, the flat pinch of the parison, parts that are not round.
#
# Kinematics, total Lagrangian. At a Gauss point, the reference covariant basis G_a = dX/dxi_a gives an orthonormal frame (e1, e2) of the
# reference tangent plane and J0 = [e1 e2]^T [G1 G2]; the current one g_a = dx/dxi_a gives the in-plane deformation gradient F = [g1 g2] J0^-1
# (3 x 2, from the reference frame to space) and C = F^T F (2 x 2, symmetric, in the reference frame). Incompressible: lambda_3^2 = 1 / det C,
# the current thickness h = H / sqrt(det C).
#
# The melt (ViscoelasticLaw of Membrane.py: modes of Maxwell or Giesekus, a solvent, the shift a_T) pulled back to the reference: with the
# conformation c of a mode and A = F^-1 c F^-T (in-plane, 2 x 2) and A33 = c33 / lambda_3^2, the upper-convected derivative becomes a plain time
# derivative, and Giesekus pulls back to (A - C^-1) C (A - C^-1):
#
#     dA/dt = -((A - C^-1) + alpha (A - C^-1) C (A - C^-1)) / (a_T lam),       the same for A33 with C33 = lambda_3^2,
#
# so a step is backward Euler at the end state, exact in the kinematics (no rotation or stretch rate to approximate): for Maxwell
# A = (A_n + k C^-1) / (1 + k), k = dt / (a_T lam), and for Giesekus the quadratic (1 + k) U + k alpha U C U = A_n - C^-1 for U = A - C^-1,
# solved in closed form through V = C^1/2 U C^1/2 (a matrix function of C^1/2 (A_n - C^-1) C^1/2). The second Piola-Kirchhoff stress of the
# wall (plane stress, sigma_33 = 0 eliminates the pressure) is
#
#     S = sum_m G_m (A_m - c33_m C^-1) + eta_s a_T (C^-1 Cdot C^-1 + tr(C^-1 Cdot) C^-1),      Cdot = (C - C_n) / dt,
#
# the mean of the layers across the thickness; with A frozen (lam -> infinity) and no solvent, S = G (I - C^-1 / det C): neo-Hookean, the
# check of the elastic limit. wrinkle=eps relaxes compression smoothly: the Cauchy stress sigma = F S F^T becomes f(sigma) with
# f(s) = (s + sqrt(s^2 + eps^2))/2 - eps/2 on its principal values, pulled back as S <- a C^-1 + b S (a and b from the two eigenvalues of S C,
# with a divided difference regularized where they are equal). Internal forces: the virtual work of S on E = (C - I)/2 over the reference
# area, f = d/dx [ sum_g w dA H S : C(x) / 2 ] with S held, and their tangent by automatic differentiation through the update.
#
# Volume: V = 1/2 integral of (x n_x + y n_y) dA over the membrane, the enclosed volume when the rest of its boundary is planes normal to z
# (the end caps at a clamp or a blow pin) or planes x = 0, y = 0 (symmetry planes): no term from them. Its exact pressure load and tangent by
# automatic differentiation, as in the axisymmetric code.
#
# The rest is the axisymmetric code: the controls (volume, pressure, the gas of a GasSupply), ViscoelasticMembrane.blow with the contact in
# time, the heat (WallThermal: columns at the nodes). The mold is MoldSurface: triangles with their normals into the cavity, the closest point by
# Source/Physics/PartWarpage.closest_on_triangles over the nearest candidates. SI units.

import numpy as np
from scipy.spatial import cKDTree

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from Source.Physics.Membrane import ViscoelasticMembrane
from Source.Physics.PartWarpage import closest_on_triangles
from Source.Pre_processing.Elements import ELEMENTS, _tri_quadrature


# ----- 2 x 2 tensors (..., 2, 2) -----

def _det(M):
    return M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]


def _inv(M):
    d = _det(M)
    return jnp.stack([jnp.stack([M[..., 1, 1], -M[..., 0, 1]], -1), jnp.stack([-M[..., 1, 0], M[..., 0, 0]], -1)], -2) / d[..., None, None]


def _eye(shape):
    return jnp.broadcast_to(jnp.eye(2), shape + (2, 2))


def _sqrtm(M):

    """Square root of symmetric positive 2 x 2 matrices: (M + sqrt(det M) I) / sqrt(tr M + 2 sqrt(det M))."""

    s = jnp.sqrt(_det(M))
    t = jnp.sqrt(M[..., 0, 0] + M[..., 1, 1] + 2.0 * s)
    return (M + s[..., None, None] * _eye(s.shape)) / t[..., None, None]


def _matrix_function(M, g, eps=1e-6):

    """g(M) = a I + b M for 2 x 2 matrices with real eigenvalues (q1, q2), b = (g(q1) - g(q2)) / (q1 - q2) with the gap regularized by eps
    (relative to the scale of M), so that it is smooth where the eigenvalues meet."""

    tr = M[..., 0, 0] + M[..., 1, 1]
    disc = jnp.maximum(0.25 * tr * tr - _det(M), 0.0)
    scale = 1.0 + jnp.abs(tr)
    d = jnp.sqrt(disc + (eps * scale) ** 2)
    q1, q2 = 0.5 * tr + d, 0.5 * tr - d
    g1, g2 = g(q1), g(q2)
    b = (g1 - g2) / (q1 - q2)
    a = g1 - b * q1
    return a[..., None, None] * _eye(a.shape) + b[..., None, None] * M


def _sym(v):
    return jnp.stack([jnp.stack([v[..., 0], v[..., 2]], -1), jnp.stack([v[..., 2], v[..., 1]], -1)], -2)


def _vec(M):
    return jnp.stack([M[..., 0, 0], M[..., 1, 1], M[..., 0, 1]], -1)


# ----- the mold -----

class MoldSurface:

    """The wall of a rigid mold in 3D: triangles (m, 3) on points (k, 3) (MembraneMesh.rectangle, revolve, merge, or a mesh of a STEP), with
    their normals (B - A) x (C - A) into the cavity (flip=True if they point out); triangles longer than max_edge of the size of the mold are
    split into smaller flat ones. signed_distance(x) gives the distance to the nearest triangle,
    positive in the cavity, and the closest points; the sign from the normal of that triangle, or the mean normal of the triangles at the same
    distance (an edge or a vertex)."""

    def __init__(self, points, triangles, flip=False, candidates=24, max_edge=0.1, exact_within=0.1):
        self.exact_within = float(exact_within)
        P = np.asarray(points, dtype=float)
        T = np.asarray(triangles, dtype=int)[:, :3]
        if flip:
            T = T[:, ::-1]
        A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        # Triangles longer than max_edge times the size of the mold are split in n x n flat ones (the same surface): the search for the
        # nearest one stays local (its bounding spheres are small).
        size = float(np.max(np.ptp(P, axis=0)))
        longest = np.max(np.stack([np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1), np.linalg.norm(A - C, axis=1)]), axis=0)
        parts = np.maximum(1, np.ceil(longest / (max_edge * size))).astype(int)
        As, Bs, Cs = [A[parts == 1]], [B[parts == 1]], [C[parts == 1]]
        for t in np.flatnonzero(parts > 1):
            k = parts[t]
            node = lambda i, j: A[t] + (B[t] - A[t]) * i / k + (C[t] - A[t]) * j / k
            for i in range(k):
                for j in range(k - i):
                    As.append(node(i, j)[None]); Bs.append(node(i + 1, j)[None]); Cs.append(node(i, j + 1)[None])
                    if i + j + 1 < k:
                        As.append(node(i + 1, j)[None]); Bs.append(node(i + 1, j + 1)[None]); Cs.append(node(i, j + 1)[None])
        self.A, self.B, self.C = np.concatenate(As), np.concatenate(Bs), np.concatenate(Cs)
        n = np.cross(self.B - self.A, self.C - self.A)
        self.normal = n / np.linalg.norm(n, axis=1)[:, None]
        centroid = (self.A + self.B + self.C) / 3.0
        self.centroid = centroid
        self.tree = cKDTree(centroid)
        self.radius = np.max(np.linalg.norm(np.stack([self.A, self.B, self.C], axis=1) - centroid[:, None], axis=2), axis=1)
        self.r_max = float(self.radius.max())
        self.k = min(int(candidates), len(self.A))
        self.size = size
        self.points, self.triangles = P, T

    def _pairs(self, x, owner, c):

        """Distances and closest points of the points x[owner] to the triangles c (flat arrays, grouped by owner in order)."""

        w, dist = closest_on_triangles(x[owner], self.A[c], self.B[c], self.C[c])
        q = w[:, 0:1] * self.A[c] + w[:, 1:2] * self.B[c] + w[:, 2:3] * self.C[c]
        return dist, q

    def signed_distance(self, x):

        """Exact within exact_within of the size of the mold (where the contact is decided). The k nearest centroids give an upper bound of
        the distance; a point whose k-th centroid is farther than that bound plus the largest bounding radius has no other candidate (the fast
        path, vectorized); the others add every triangle of a ball query whose own bounding sphere comes closer than the bound. Farther away
        the bound of the k nearest is returned (the point is far from the wall either way)."""

        x = np.atleast_2d(np.asarray(x, dtype=float))
        m = len(x)
        dk, near = self.tree.query(x, k=self.k)
        dk, near = dk.reshape(m, -1), near.reshape(m, -1)
        owner = np.repeat(np.arange(m), near.shape[1])
        c = near.ravel()
        dist, q = self._pairs(x, owner, c)
        upper = dist.reshape(m, -1).min(axis=1)
        slow = np.flatnonzero((dk[:, -1] - self.r_max < upper) & (upper < self.exact_within * self.size))
        if len(slow):
            balls = self.tree.query_ball_point(x[slow], upper[slow] + self.r_max)
            lens = np.array([len(b) for b in balls], dtype=int)
            o2 = np.repeat(slow, lens)
            c2 = np.concatenate([np.asarray(b, dtype=int) for b in balls])
            lower = np.linalg.norm(x[o2] - self.centroid[c2], axis=1) - self.radius[c2]
            keep = lower <= upper[o2] * (1.0 + 1e-12) + 1e-15 * self.size
            o2, c2 = o2[keep], c2[keep]
            d2, q2 = self._pairs(x, o2, c2)
            owner, c = np.concatenate([owner, o2]), np.concatenate([c, c2])
            dist, q = np.concatenate([dist, d2]), np.concatenate([q, q2])
        best = np.full(m, np.inf)
        np.minimum.at(best, owner, dist)
        on = dist <= best[owner] + 1e-12 * self.size                          # the nearest triangles (several at an edge or a vertex)
        nrm = np.zeros((m, 3))
        np.add.at(nrm, owner[on], self.normal[c[on]])
        first = np.zeros(m, dtype=int)
        idx = np.flatnonzero(on)
        first[owner[idx[::-1]]] = idx[::-1]                                    # one nearest triangle per point
        qq = q[first]
        sign = np.where(np.einsum('kd,kd->k', x - qq, nrm) >= 0.0, 1.0, -1.0)
        return sign * best, qq


# ----- the membrane -----

class Membrane3D(ViscoelasticMembrane):

    """The viscoelastic membrane on a surface mesh: points X (n, 3), triangles conn (m, 3 or 6), reference thickness H (a number or one per
    node), a ViscoelasticLaw, `layers` across the thickness, `wrinkle` [Pa] (see the header). Everything else as ViscoelasticMembrane: fix /
    fix_where (components 0, 1, 2 = x, y, z), blow(t_end, dt, pressure= | volume= | gas=, mold=MoldSurface, thermal=WallThermal)."""

    nd = 3

    def __init__(self, X, conn, H, law, layers=1, wrinkle=None, quadrature=None, sign=None):
        self.X = np.asarray(X, dtype=float).copy()
        self.conn = np.asarray(conn, dtype=int)
        self.n = len(self.X)
        nne = self.conn.shape[1]
        self.element = ELEMENTS[{3: 'tri3', 6: 'tri6'}[nne]]
        self.H = np.broadcast_to(np.asarray(H, dtype=float), (self.n,)).copy()
        self.law = law
        self.layers = int(layers)
        self.wrinkle = None if wrinkle is None else float(wrinkle)
        self.plane = False
        # stresses: 1 point (tri3) or 3 (tri6); the volume, a polynomial of degree 4 on tri6, with 7 so that it is exact
        xi, self.w = _tri_quadrature(quadrature if quadrature is not None else (1 if nne == 3 else 2))
        N, dN = self.element.shape(xi)
        self.N, self.dN = N, dN                                                   # (ng, nne), (ng, nne, 2)
        xv, self.wv = _tri_quadrature(1 if nne == 3 else 3)
        self.Nv, dNv = self.element.shape(xv)
        self.dNv = dNv
        self._reference(xi)
        self.dofs = (3 * self.conn[:, :, None] + np.arange(3)).reshape(len(self.conn), -1)
        self.fixed = np.zeros(3 * self.n, dtype=bool)
        self.stuck = np.zeros(self.n, dtype=bool)
        self.stuck_volume = np.full(self.n, np.nan)
        self.stuck_time = np.full(self.n, np.nan)
        self.x = self.X.copy()
        self.p = 0.0
        self.iterations = []
        nel, ng = len(self.conn), len(self.w)
        self.A = np.zeros((nel, ng, self.layers, law.modes, 3))
        self.A[..., 0] = self.A[..., 1] = 1.0                                     # A = I: at rest in the reference
        self.A33 = np.ones((nel, ng, self.layers, law.modes))
        self.C_n = np.zeros((nel, ng, 3))
        self.C_n[..., 0] = self.C_n[..., 1] = 1.0
        self.aT = np.ones((nel, ng, self.layers))
        self.S = np.zeros((nel, ng, 3))
        self.t, self.dt, self.thermal = 0.0, None, None
        self._build()
        self.sign = 1.0
        V = self.volume(self.X)
        if sign is not None:
            self.sign = float(np.sign(sign))
        elif V != 0.0:
            self.sign = 1.0 if V > 0 else -1.0
        else:
            raise ValueError("La referencia no encierra volumen: indique `sign` (+1 o -1).")
        self.V0 = self.volume(self.X)

    def _reference(self, xi):

        """Per element and Gauss point: J0^-1, the reference normal and w dA. Also the same at the element nodes, for the nodal thickness."""

        def frames(dN):
            G = np.einsum('gka,ekd->egda', dN, self.X[self.conn])               # (nel, ng, 3, 2): G1, G2
            n = np.cross(G[..., 0], G[..., 1])
            area = np.linalg.norm(n, axis=-1)
            if np.any(area <= 0):
                raise ValueError("Triángulo degenerado en la malla de referencia.")
            e1 = G[..., 0] / np.linalg.norm(G[..., 0], axis=-1)[..., None]
            e2 = np.cross(n / area[..., None], e1)
            J0 = np.stack([np.stack([np.sum(e1 * G[..., 0], -1), np.sum(e1 * G[..., 1], -1)], -1),
                           np.stack([np.sum(e2 * G[..., 0], -1), np.sum(e2 * G[..., 1], -1)], -1)], -2)
            return np.linalg.inv(J0), n / area[..., None], area, np.stack([e1, e2], axis=-1)

        self.J0inv, self.n_ref, area, self.frame = frames(self.dN)          # frame: (nel, ng, 3, 2), the reference e1, e2
        self.wdA = self.w * area                                                 # (nel, ng)
        _, dNn = self.element.shape(self.element.nodes)
        self.J0inv_nodes, _, _, _ = frames(dNn)
        self.dN_nodes = dNn

    # ----- kernels -----

    def _build(self):
        N, dN, law = jnp.asarray(self.N), jnp.asarray(self.dN), self.law
        G, lam, alpha, eta = jnp.asarray(law.G), jnp.asarray(law.lam), jnp.asarray(law.alpha), law.eta_s
        maxwell = bool(np.all(law.alpha == 0.0))
        eps = self.wrinkle

        def cauchy_green(xf, J0inv):
            g = jnp.einsum('gka,kd->gda', dN, xf.reshape(-1, 3))               # (ng, 3, 2)
            F = g @ J0inv                                                       # (ng, 3, 2)
            return jnp.einsum('gda,gdb->gab', F, F), g

        def update(C, A_n, A33_n, aT, dt):
            Ci = _inv(C)                                                        # (ng, 2, 2)
            detC = _det(C)
            k = dt / (lam * aT[..., None])                                      # (ng, L, m)
            An = _sym(A_n)                                                      # (ng, L, m, 2, 2)
            Q = An - Ci[:, None, None]
            if maxwell:
                U = Q / (1.0 + k)[..., None, None]
            else:
                Cs = _sqrtm(C)
                Csi = _inv(Cs)
                Qt = Cs[:, None, None] @ Q @ Cs[:, None, None]
                kk, aa = k, jnp.broadcast_to(alpha, k.shape)
                g = lambda q: 2.0 * q / ((1.0 + kk) + jnp.sqrt((1.0 + kk) ** 2 + 4.0 * aa * kk * q))
                V = _matrix_function(Qt, g)
                U = Csi[:, None, None] @ V @ Csi[:, None, None]
            A = U + Ci[:, None, None]
            l3sq = 1.0 / detC
            q33 = A33_n - detC[:, None, None]                                   # C33^-1 = 1 / lambda_3^2 = det C
            u33 = 2.0 * q33 / ((1.0 + k) + jnp.sqrt((1.0 + k) ** 2 + 4.0 * alpha * k * l3sq[:, None, None] * q33))
            A33 = u33 + detC[:, None, None]
            return A, A33, Ci, l3sq

        def stress(xf, J0inv, A_n, A33_n, C_n, aT, dt):
            C, _ = cauchy_green(xf, J0inv)
            A, A33, Ci, l3sq = update(C, A_n, A33_n, aT, dt)
            c33 = l3sq[:, None, None] * A33                                     # (ng, L, m)
            S = jnp.sum(G[:, None, None] * (A - c33[..., None, None] * Ci[:, None, None]), axis=2)        # (ng, L, 2, 2)
            Cdot = (C - _sym(C_n)) / dt
            CiCd = Ci @ Cdot
            solvent = eta * aT[..., None, None] * (CiCd @ Ci + (CiCd[..., 0, 0] + CiCd[..., 1, 1])[..., None, None] * Ci)[:, None]
            S = jnp.mean(S + solvent, axis=1)                                   # (ng, 2, 2)
            if eps is not None:
                M = S @ C                                                       # eigenvalues: the principal Cauchy stresses
                f = lambda s: 0.5 * (s + jnp.sqrt(s * s + eps * eps)) - 0.5 * eps
                tr = M[..., 0, 0] + M[..., 1, 1]
                d = jnp.sqrt(jnp.maximum(0.25 * tr * tr - _det(M), 0.0) + (1e-6 * (eps + jnp.abs(tr))) ** 2)
                s1, s2 = 0.5 * tr + d, 0.5 * tr - d
                b = (f(s1) - f(s2)) / (s1 - s2)
                a = f(s1) - b * s1
                S = a[..., None, None] * Ci + b[..., None, None] * S
            return S, A, A33, C

        def force(xf, J0inv, wdA, He, A_n, A33_n, C_n, aT, dt):
            S, _, _, _ = stress(xf, J0inv, A_n, A33_n, C_n, aT, dt)
            coef = wdA * (N @ He)

            def work(y):
                Cy, _ = cauchy_green(y, J0inv)
                return 0.5 * jnp.sum(coef[:, None, None] * S * Cy)

            return jax.grad(work)(xf)

        Nv, dNv, wv = jnp.asarray(self.Nv), jnp.asarray(self.dNv), jnp.asarray(self.wv)

        def volume(xf):
            xe = xf.reshape(-1, 3)
            g = jnp.einsum('gka,kd->gda', dNv, xe)
            n = jnp.cross(g[..., 0], g[..., 1])
            p = Nv @ xe
            return 0.5 * jnp.sum(wv * (p[:, 0] * n[:, 0] + p[:, 1] * n[:, 1]))

        axes = (0, 0, 0, 0, 0, 0, 0, 0, None)
        self._vforce = jax.jit(jax.vmap(force, in_axes=axes))
        self._vtangent = jax.jit(jax.vmap(jax.jacfwd(force), in_axes=axes))
        self._vstate = jax.jit(jax.vmap(stress, in_axes=(0, 0, 0, 0, 0, 0, None)))
        self._volume = jax.jit(jax.vmap(volume))
        self._dvolume = jax.jit(jax.vmap(jax.grad(volume)))
        self._d2volume = jax.jit(jax.vmap(jax.hessian(volume)))
        self._cg = jax.jit(jax.vmap(cauchy_green))

    def _args(self, xf):
        return (self._elements(xf.reshape(-1, 3)), self.J0inv, self.wdA, self.H[self.conn], self.A, self.A33, self.C_n, self.aT, self.dt)

    def _normals(self, x):
        _, g = self._cg(self._elements(np.asarray(x).reshape(-1, 3)), self.J0inv)
        g = np.asarray(g)
        return np.cross(g[..., 0], g[..., 1])

    def _valid(self, xf):

        """No element folds over within the step: its normal at every Gauss point keeps the side of the one at the start of the step (not of the
        reference: a wall may turn by 90 degrees or more over the blow, as where it lies down on the end faces of the mold)."""

        start = getattr(self, 'x_n', None)
        n0 = self.n_ref if start is None else self._normals(start)
        return bool(np.all(np.einsum('egd,egd->eg', self._normals(xf), n0) > 0.0))

    def _sync(self):

        """C of the start of the step from the current positions (after a small projection onto the mold), the melt unchanged."""

        self.C_n = np.asarray(_vec(self._cg(self._elements(self.x), self.J0inv)[0]))

    def _accept(self):
        S, A, A33, C = self._vstate(self._elements(self.x), self.J0inv, self.A, self.A33, self.C_n, self.aT, self.dt)
        self.A, self.A33 = np.asarray(_vec(A)), np.asarray(A33)
        self.C_n, self.S = np.asarray(_vec(C)), np.asarray(_vec(S))

    # ----- quantities -----

    def cauchy_green(self, x=None):

        """C (nel, ng, 2, 2) at the Gauss points, in the reference frame."""

        C, _ = self._cg(self._elements(self.x if x is None else x), self.J0inv)
        return np.asarray(C)

    def stretches(self, x=None):

        """Principal stretches in the plane (the larger first) and the thickness stretch at the Gauss points, each (nel, ng)."""

        C = self.cauchy_green(x)
        tr, det = C[..., 0, 0] + C[..., 1, 1], C[..., 0, 0] * C[..., 1, 1] - C[..., 0, 1] ** 2
        d = np.sqrt(np.maximum(0.25 * tr ** 2 - det, 0.0))
        return np.sqrt(0.5 * tr + d), np.sqrt(0.5 * tr - d), 1.0 / np.sqrt(det)

    def stresses(self, x=None):

        """Principal Cauchy stresses of the wall [Pa] at the Gauss points at the end of the last step (the eigenvalues of S C)."""

        S, C = np.asarray(_sym(self.S)), np.asarray(_sym(self.C_n))
        M = S @ C
        tr, det = M[..., 0, 0] + M[..., 1, 1], M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
        d = np.sqrt(np.maximum(0.25 * tr ** 2 - det, 0.0))
        return 0.5 * tr + d, 0.5 * tr - d

    def thickness(self, x=None):

        """Current thickness at the nodes, H / sqrt(det C), the mean of the elements that share the node."""

        x = np.asarray(self.x if x is None else x, dtype=float)
        g = np.einsum('jka,ekd->ejda', self.dN_nodes, x[self.conn])             # at the element nodes
        F = g @ self.J0inv_nodes
        C = np.einsum('ejda,ejdb->ejab', F, F)
        h = self.H[self.conn] / np.sqrt(C[..., 0, 0] * C[..., 1, 1] - C[..., 0, 1] ** 2)
        out = np.zeros(self.n)
        count = np.zeros(self.n)
        np.add.at(out, self.conn, h)
        np.add.at(count, self.conn, 1.0)
        return out / count

    def polymer_volume(self, x=None):

        """Volume of the wall material: integral of h over the current area, H dA of the reference (incompressible)."""

        C = self.cauchy_green(x)
        detC = C[..., 0, 0] * C[..., 1, 1] - C[..., 0, 1] ** 2
        Hg = np.einsum('gk,ek->eg', self.N, self.H[self.conn])
        return float(np.sum(self.wdA * Hg * np.sqrt(detC) / np.sqrt(detC)))

    def fix_where(self, selector, components=None, value=None):

        """fix() on the nodes where selector(X, Y, Z) is True (reference coordinates)."""

        self.fix(np.flatnonzero(selector(self.X[:, 0], self.X[:, 1], self.X[:, 2])), components, value)

    def set_conformation(self, c_axes, directions):

        """The melt at rest in the reference with a memory: c_axes (nel, ng, layers or 1, modes, 3) the conformation along two orthogonal
        tangent directions and across the thickness, directions (nel, ng, 3) the first of them (unit, tangent; the second is n x it). Gives
        A = c1 d1 d1 + c2 d2 d2 in the reference frame and A33 = c3 (the reference is the current state: F = I)."""

        d1 = np.asarray(directions, dtype=float)
        d2 = np.cross(self.n_ref, d1)
        p1 = np.einsum('egd,egda->ega', d1, self.frame)                      # components in (e1, e2)
        p2 = np.einsum('egd,egda->ega', d2, self.frame)
        c = np.broadcast_to(np.asarray(c_axes, dtype=float), self.A.shape[:-1] + (3,))
        c1, c2 = c[..., 0], c[..., 1]
        q1, q2 = p1[:, :, None, None], p2[:, :, None, None]
        self.A = np.stack([c1 * q1[..., 0] ** 2 + c2 * q2[..., 0] ** 2,
                           c1 * q1[..., 1] ** 2 + c2 * q2[..., 1] ** 2,
                           c1 * q1[..., 0] * q1[..., 1] + c2 * q2[..., 0] * q2[..., 1]], axis=-1)
        self.A33 = c[..., 2].copy()

    def write_vtu(self, path, **fields):

        """The current surface to a VTK file (Source/Post_processing/VTK.py) with the thickness, the reference thickness, the contact (stuck,
        stuck_time) and any other nodal fields given as name=array (n,)."""

        from types import SimpleNamespace
        from Source.Post_processing.VTK import write_vtu

        mesh = SimpleNamespace(coords=np.asarray(self.x, dtype=float), conn=self.conn, element_type=self.element.name)
        data = {'espesor': self.thickness(), 'espesor_inicial': self.H, 'pegado': self.stuck.astype(float),
                'instante_contacto': np.nan_to_num(self.stuck_time, nan=-1.0)}
        if self.thermal is not None:
            data['T_media'] = self.thermal.mean()
        data.update({k: np.asarray(v, dtype=float) for k, v in fields.items()})
        return write_vtu(path, mesh, data)
