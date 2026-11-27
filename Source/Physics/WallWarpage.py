# Shrinkage and warpage of a blown part (stage S6 of docs/PLAN_SOPLADO.md). The wall of an axisymmetric membrane (Membrane.py) on the mold,
# its midsurface with the thickness h of every node and the temperature across it (the columns of WallThermal), becomes a thin 3D solid: the
# meridian revolved over a sector and pushed out along its normal by +-h/2, quadratic hexahedra (hex27: a box mesh of
# Source/Pre_processing/Mesh.py generate3DMesh whose nodes are moved onto the wall, so the connectivity is that of gmsh), the nodes of the box
# along the meridian matching those of the membrane. Every layer wants to change its size by the change of its specific volume (a Tait PVT law,
# with the relative crystallinity X of the layer if it is known, or any function), the same in every direction, plus the recovery of its frozen
# molecular orientation (anisotropic, below). The part (Elasticity, linear, isotropic: the cold solid) cannot give every layer its own strain:
# what is left are its warpage and its residual stresses. Two ways:
#
#   solve():   the wall is stress-free at the ejection (as in Source/Physics/Warpage.py: the hot layers have relaxed) and every layer goes from
#              its state at the ejection to room temperature at once.
#   history(): the stresses built up from the moment each layer solidifies (T below T_solid): incremental linear elasticity over the recorded
#              cooling (snapshots of WallThermal), a molten layer with a modulus E_melt E (about nothing) and no eigenstrain, a solid one
#              with E and the increment of its eigenstrain; the outer face held by the mold where the membrane node is stuck (until the
#              ejection), then released: the stresses the mold held become warpage. A layer solidifies stress-free; one that solidifies after
#              the ejection does it on the part as it is then.
#
# Orientation: the conformation of the melt (ViscoelasticMembrane.c, meridian, hoop and thickness) is frozen as the layer solidifies; a fraction
# `recovery` of its elastic strain comes back as the part relaxes: eps_i = -recovery dev(L)_i, L_i = sum_m G_m ln(c_mi) / (2 sum_m G_m), in
# the frame of the wall (meridian, hoop, normal); volume-preserving. `recovery` is a parameter of the material and of the conditions (time and
# temperature after the ejection), to be fitted to measured shrinkages: 0 none, 1 the whole elastic strain stored in the melt.
#
# Symmetry: a sector from theta = 0 to pi/2 holds u_y on the plane y = 0 and u_x on x = 0; one node (the middle of the meridian) is held
# in z when the mold does not hold the part.
#
# WallWarpage3D does the same for the wall of a Membrane3D (triangles of 6 nodes): every triangle pushed out along the normal of its nodes is a
# wedge (prism of 18 nodes) per layer, split into three tet10 by the rule of the vertex numbers (the diagonal of every quadrilateral face goes
# from the bottom of its lower-numbered vertex to the top of the other one, so that the neighbouring wedges match); all the mid-nodes of the
# tetrahedra are nodes of the wedge. Its orientation is the conformation of the melt pushed forward to space, c = F A F^T + c33 n n.
# The rigid modes the constraints leave (symmetry planes found on the mesh, or none) are held by Lagrange multipliers.
#
# Not here: the modulus as a function of temperature and crystallinity (one E for the solid), creep after the ejection, the large rotations of
# a soft region (a molten part next to a thin solid skin moves with no stiffness: hold it, or use X_solid). SI units, T in C.

import numpy as np
import scipy.sparse as sp

from Source.Physics.Elasticity import Elasticity, isotropic_stiffness, isotropic_strain, von_mises
from Source.Physics.Warpage import shrinkage_strain
from Source.Pre_processing.Mesh import Mesh
from Source.enums import ElementType

AMBIENT = 1e5


def meridian_normals(x, conn):

    """Unit normals of the meridian (r, z) at its nodes, away from the axis for a meridian going up (the side of the mold): the tangent turned
    by -90 degrees, (dz, -dr), the mean of the elements that share the node."""

    n = np.zeros_like(x)
    for nodes in conn:
        t = x[nodes[-1]] - x[nodes[0]]
        n[nodes] += np.array([t[1], -t[0]]) / np.linalg.norm(t)
    return n / np.linalg.norm(n, axis=1)[:, None]


def volume_potential(shrinkage, T, X=None, T_room=25.0):

    """The isotropic strain of a layer at (T, X) up to a constant: its differences between two states are the eigenstrain between them.
    shrinkage: a TaitPVT (one third of the log of the specific volume at ambient pressure; with X, specific_volume_crystallinity) or a
    function: shrinkage(T) (or shrinkage(T, X) when X is given) the strain from T to room temperature, as in solve()."""

    T = np.asarray(T, dtype=float)
    if hasattr(shrinkage, 'specific_volume'):
        v = shrinkage.specific_volume(AMBIENT, T) if X is None else shrinkage.specific_volume_crystallinity(AMBIENT, T, np.asarray(X, dtype=float))
        return np.log(np.asarray(v, dtype=float)) / 3.0
    return -np.asarray(shrinkage(T) if X is None else shrinkage(T, X), dtype=float)


def local_tensor(eps_local, a_m, a_t, a_n):

    """Voigt strain (engineering shears) of the principal strains eps_local (..., 3) along the unit vectors a_m, a_t, a_n (..., 3)."""

    E = (eps_local[..., 0, None, None] * a_m[..., :, None] * a_m[..., None, :] + eps_local[..., 1, None, None] * a_t[..., :, None] * a_t[..., None, :]
         + eps_local[..., 2, None, None] * a_n[..., :, None] * a_n[..., None, :])
    return np.stack([E[..., 0, 0], E[..., 1, 1], E[..., 2, 2], 2 * E[..., 0, 1], 2 * E[..., 0, 2], 2 * E[..., 1, 2]], axis=-1)


def record(membrane, thermal):

    """A snapshot of the cooling for WallWarpage.history: (time, temperature columns, crystallinity columns or None, nodes held by the mold:
    the stuck ones and the clamped ones, since the pinch and the blow pin are part of the mold). Use it in blow's on_step, e.g.
    on_step=lambda m: snaps.append(record(m, thermal))."""

    X = None if thermal.X is None else thermal.X.copy()
    held = np.asarray(membrane.fixed).reshape(-1, membrane.nd).all(axis=1) | np.asarray(membrane.stuck, dtype=bool)
    return (float(membrane.t), thermal.T.copy(), X, held.copy())


def cool_in_air(thermal, duration, dt, every=1, t0=None):

    """The ejected wall cooling in air for `duration` [s] (no node in contact with the mold): the snapshots of WallThermal every `every` steps."""

    n = thermal.T.shape[0]
    t = thermal.time if t0 is None else float(t0)
    free = np.zeros(n, dtype=bool)
    out = []
    steps = int(np.ceil(duration / dt - 1e-9))
    for s in range(steps):
        thermal.step(dt, contact=free)
        t += dt
        if (s + 1) % every == 0 or s == steps - 1:
            out.append((t, thermal.T.copy(), None if thermal.X is None else thermal.X.copy(), free.copy()))
    return out


class WallWarpage:

    """The wall of `membrane` (an axisymmetric membrane of order 2 on the mold) as a thin solid of hex27: n_theta elements over the quarter
    (theta1 = pi/2, the planes x = 0 and y = 0 of symmetry), `layers` elements across the thickness, Young's modulus E [Pa] and Poisson's ratio
    nu of the cold solid. set_temperature, set_crystallinity, set_orientation and solve(shrinkage); or history(snapshots, shrinkage, T_solid)."""

    def __init__(self, membrane, n_theta=4, theta1=np.pi / 2, layers=2, E=1.0e9, nu=0.4, E_melt=1e-6):
        if membrane.conn.shape[1] != 3 or getattr(membrane, 'plane', False):
            raise ValueError("WallWarpage necesita una membrana axisimétrica de orden 2 (elementos de 3 nodos).")
        self.membrane = membrane
        x = np.asarray(membrane.x, dtype=float)
        h = membrane.thickness()
        nrm = meridian_normals(x, membrane.conn)
        ns = len(membrane.conn)
        self.layers, self.n_theta, self.theta1 = int(layers), int(n_theta), float(theta1)
        if not np.isclose(self.theta1, np.pi / 2):
            raise ValueError("WallWarpage usa un sector de 90 grados con sus planos de simetría.")
        self.E, self.nu, self.E_melt = float(E), float(nu), float(E_melt)
        mesh = Mesh()
        mesh.generate3DMesh((1.0, 1.0, 1.0), (ns, self.n_theta, self.layers), ElementType.hexahedron, order=2)
        gx, gy, gz = 2 * ns + 1, 2 * self.n_theta + 1, 2 * self.layers + 1
        i, j, k = np.meshgrid(np.arange(gx), np.arange(gy), np.arange(gz), indexing='ij')
        i, j, k = i.transpose(2, 1, 0).ravel(), j.transpose(2, 1, 0).ravel(), k.transpose(2, 1, 0).ravel()   # node order: x, then y, then z
        zeta = k / (gz - 1) - 0.5                                                 # across the thickness, -1/2 (inside) to 1/2 (mold side)
        theta = self.theta1 * j / (gy - 1)
        r = x[i, 0] + zeta * h[i] * nrm[i, 0]
        z = x[i, 1] + zeta * h[i] * nrm[i, 1]
        P = np.column_stack([r * np.cos(theta), r * np.sin(theta), z])
        for node, p in zip(mesh.NL, P):
            node.coor = tuple(float(v) for v in p)
        self.mesh = mesh
        self.i, self.j, self.k, self.zeta = i, j, k, zeta + 0.5                 # meridian node, around, across, and 0 (inside) to 1 (mold side)
        self.theta = theta
        self.solid = Elasticity(mesh, E=E, nu=nu)
        self.symmetry = np.concatenate([3 * np.flatnonzero(j == 0) + 1, 3 * np.flatnonzero(j == gy - 1)])   # u_y on y = 0, u_x on x = 0
        self.outer = (k == gz - 1)                                                # the mold side
        self.anchor = int(np.flatnonzero((i == ns) & (j == 0) & (k == self.layers))[0])   # the middle of the meridian: no translation along z
        # the frame of the wall at the nodes: meridian tangent, hoop, normal (away from the axis)
        nr, nz = nrm[i, 0], nrm[i, 1]
        c, s = np.cos(theta), np.sin(theta)
        self.a_n = np.column_stack([nr * c, nr * s, nz])
        self.a_t = np.column_stack([-s, c, np.zeros_like(s)])
        self.a_m = np.column_stack([-nz * c, -nz * s, nr])                       # (dr, dz) = (-n_z, n_r)
        self.T = None
        self.X = None
        self.eps_orientation = np.zeros((len(i), 6))
        self.sigma = None

    # ----- the state at the ejection -----

    def _columns(self, values):

        """(n_membrane, cells) columns (cell 0 inside) interpolated across the thickness at the nodes of the solid; one value per membrane
        node; or a number."""

        T = np.asarray(values, dtype=float)
        if T.ndim == 0:
            return np.full(len(self.i), float(T))
        if T.ndim == 1:
            return T[self.i]
        m = T.shape[1]
        if m == 1:
            return T[self.i, 0]
        centres = (np.arange(m) + 0.5) / m
        out = np.empty(len(self.i))
        for a in np.unique(self.i):
            sel = self.i == a
            out[sel] = np.interp(self.zeta[sel], centres, T[a])
        return out

    def set_temperature(self, T_columns):

        """Temperatures at the ejection: (n_membrane, cells) columns of WallThermal, one value per membrane node, or a number."""

        self.T = self._columns(T_columns)
        return self.T

    def set_crystallinity(self, X_columns):

        """Relative crystallinity at the ejection, the same shapes as set_temperature (WallThermal.X with kinetics)."""

        self.X = None if X_columns is None else self._columns(X_columns)
        return self.X

    def set_orientation(self, recovery, conformation=None, G=None):

        """The recovery of the frozen orientation: a fraction `recovery` of the elastic strain of the melt, from the conformations
        (nel, ng, layers, modes, 3) of the membrane (default its own: ViscoelasticMembrane.c; meridian, hoop, thickness) weighted by the moduli
        G of the modes (default those of its law). Returns the eigenstrain at the nodes of the solid (n, 6)."""

        mb = self.membrane
        c = np.asarray(mb.c if conformation is None else conformation, dtype=float)
        G = np.asarray(mb.law.G if G is None else G, dtype=float)
        L = np.einsum('m,eglmi->egli', G, 0.5 * np.log(c)) / G.sum()                 # (nel, ng, layers, 3)
        L = L - L.mean(axis=-1, keepdims=True)
        # to the membrane nodes: the mean of the Gauss values weighted by the shape functions
        N = np.asarray(mb.N)                                                       # (ng, nne)
        num = np.zeros((mb.n,) + L.shape[2:])
        den = np.zeros(mb.n)
        for e, nodes in enumerate(mb.conn):
            num[nodes] += np.einsum('ga,gli->ali', np.abs(N), L[e])
            den[nodes] += np.abs(N).sum(axis=0)
        Ln = num / den[:, None, None]                                              # (n_membrane, layers, 3)
        local = np.stack([self._columns(Ln[:, :, a]) for a in range(3)], axis=-1)  # at the solid nodes
        self.eps_orientation = local_tensor(-float(recovery) * local, self.a_m, self.a_t, self.a_n)
        return self.eps_orientation

    # ----- the part stress-free at the ejection -----

    def solve(self, shrinkage, T_room=25.0, X_room=None):

        """Displacement (n_solid, 3) after cooling to T_room from the state at the ejection (stress-free), plus the recovery of the orientation:
        shrinkage a TaitPVT (Warpage.shrinkage_strain; with set_crystallinity, the specific volume of the crystallinity, X_room at room
        temperature: default the crystallinity at the ejection) or a function eps(T) (eps(T, X) with the crystallinity; negative: contraction)."""

        if self.T is None:
            raise ValueError("Falta set_temperature.")
        if self.X is None:
            eps = shrinkage_strain(shrinkage, self.T, T_room) if hasattr(shrinkage, 'specific_volume') else np.asarray(shrinkage(self.T), dtype=float)
        else:
            Xr = self.X if X_room is None else np.broadcast_to(np.asarray(X_room, dtype=float), self.X.shape)
            eps = volume_potential(shrinkage, T_room, Xr) - volume_potential(shrinkage, self.T, self.X)
        self.eps = eps
        eps_nodes = np.stack([isotropic_strain(e) for e in eps]) + self.eps_orientation
        el = self.solid
        C = np.broadcast_to(isotropic_stiffness(self.E, self.nu), (el.nel, el.ngp, 6, 6))
        du, self.sigma = self._solve_increment(C, self._gauss(eps_nodes), np.zeros((el.nel, el.ngp, 6)), self._fixed(None))
        el.set_eigenstrain(eps_nodes, at='nodes')                                 # so that solid.stress() is the residual stress too
        el.u = du.reshape(el.n, 3)
        return el.u

    # ----- the stresses of the cooling, from the solidification of each layer -----

    def _gauss(self, nodal):
        d = self.solid.disc
        return np.einsum('gk,ek...->eg...', d.N, np.asarray(nodal)[d.conn])

    def _solve_increment(self, C, deps, sigma, fixed):

        """One increment: K(C) du = integral B^T (C deps - sigma) with du = 0 on `fixed` (the residual of sigma is zero where the part was
        free already; where a constraint is released it is the load that springs the part back). Returns du (3n) and the new stress."""

        import pypardiso
        el = self.solid
        el.set_stiffness(C)
        K = el.stiffness()
        w = el.disc.detJw
        load = np.einsum('egab,egb->ega', C, deps) - sigma
        fe = np.einsum('eg,egai,ega->ei', w, el.Bm, load, optimize=True)
        f = np.zeros(3 * el.n)
        np.add.at(f, el.dofs.ravel(), fe.ravel())
        free = np.setdiff1d(np.arange(3 * el.n), fixed)
        du = np.zeros(3 * el.n)
        R = self._rigid_left(fixed)
        if R is None:
            du[free] = pypardiso.spsolve(K[free][:, free].tocsc(), f[free])
        else:                                                                     # rigid modes the constraints leave: Lagrange multipliers
            from scipy.sparse.linalg import spsolve                              # (SuperLU pivots the saddle point exactly; PARDISO
            Rf = sp.csr_matrix(R[:, free] * (abs(K.diagonal()).mean() / np.abs(R).max()))     # perturbs its small pivots: 1e-7)
            A = sp.bmat([[K[free][:, free], Rf.T], [Rf, None]], format='csc')
            du[free] = spsolve(A, np.concatenate([f[free], np.zeros(R.shape[0])]))[:len(free)]
        de = np.einsum('egai,ei->ega', el.Bm, du[el.dofs])
        return du, sigma + np.einsum('egab,egb->ega', C, de - deps)

    def _rigid_left(self, fixed):

        """The combinations of the six rigid modes that the prescribed dofs do not stop (rows over all the dofs), or None."""

        key = hash(np.asarray(fixed).tobytes())
        cache = self.__dict__.setdefault('_rigid_cache', {})
        if key not in cache:
            Rm = self.solid._rigid_constraints().toarray()                         # (6, 3n)
            Rm = Rm / np.linalg.norm(Rm, axis=1)[:, None]
            if len(fixed):
                _, sv, Vt = np.linalg.svd(Rm[:, fixed].T, full_matrices=True)       # modes a with a . Rm[:, fixed] = 0
                rank = int(np.sum(sv > 1e-9 * max(sv.max(), 1e-300)))
                left = Vt[rank:]
            else:
                left = np.eye(6)
            cache[key] = None if len(left) == 0 else left @ Rm
        return cache[key]

    def _fixed(self, stuck):

        """The prescribed dofs: the symmetry planes, and the outer face of the nodes the mold holds (stuck: membrane nodes, or None); a free
        part is held in z at the anchor."""

        dofs = [self.symmetry]
        held = np.zeros(len(self.i), dtype=bool) if stuck is None else (self.outer & np.asarray(stuck, dtype=bool)[self.i])
        if np.any(held):
            nodes = np.flatnonzero(held)
            dofs.append((3 * nodes[:, None] + np.arange(3)).ravel())
        elif self.anchor is not None:
            dofs.append(np.array([3 * self.anchor + 2]))
        return np.unique(np.concatenate(dofs)).astype(int)

    def history(self, snapshots, shrinkage, T_solid, T_room=25.0, X_solid=None, recovery_at_end=True, to_room=True, verbose=False):

        """The residual stresses and the warpage from the recorded cooling: snapshots (time, T columns, X columns or None, stuck nodes of the
        membrane) in time order (`record` in blow's on_step, then `cool_in_air` after the ejection); shrinkage as in volume_potential. A layer
        is solid from the first snapshot where T < T_solid (or, with crystallinities and X_solid, X > X_solid). The outer face of a stuck node
        is held by the mold. After the last snapshot the free part cools to T_room (the crystallinity as it is) and, with set_orientation, the
        orientation recovers (recovery_at_end); to_room=False stops at the last snapshot (the stresses in the mold, if it holds the part).
        Returns the displacement (n_solid, 3); the stresses in self.sigma (Gauss points)."""

        el = self.solid
        nel, ngp = el.nel, el.ngp
        Cs = isotropic_stiffness(self.E, self.nu)
        u = np.zeros(3 * el.n)
        sigma = np.zeros((nel, ngp, 6))
        solid = np.zeros((nel, ngp), dtype=bool)
        phi_prev = None
        released = False

        steps = list(snapshots)
        last = steps[-1]
        if to_room:
            steps.append((None, float(T_room), last[2], np.zeros(self.membrane.n, dtype=bool)))   # the free part to room temperature
        for t, Tc, Xc, stuck in steps:
            T = self._gauss(self._columns(Tc))
            X = None if Xc is None else np.clip(self._gauss(self._columns(Xc)), 0.0, 1.0)
            phi = volume_potential(shrinkage, T, X)
            now = solid | ((T < T_solid) if (X is None or X_solid is None) else (X > X_solid))
            if phi_prev is None:
                solid, phi_prev = now, phi
                continue
            deps = np.where(solid[..., None], (phi - phi_prev)[..., None] * np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), 0.0)
            factor = np.where(now, 1.0, self.E_melt)
            C = factor[..., None, None] * Cs
            du, sigma = self._solve_increment(C, deps, sigma, self._fixed(stuck))
            u += du
            solid, phi_prev = now, phi
            if verbose:
                print(f"   t = {t}: sólido {solid.mean():.2f}, |du| {np.abs(du).max():.2e}", flush=True)
        if to_room and recovery_at_end and np.any(self.eps_orientation):
            C = np.where(solid, 1.0, self.E_melt)[..., None, None] * Cs
            du, sigma = self._solve_increment(C, self._gauss(self.eps_orientation), sigma, self._fixed(None))
            u += du
        self.solid_mask = solid
        self.sigma = sigma
        el.u = u.reshape(el.n, 3)
        return el.u

    # ----- results -----

    def points(self):
        return np.asarray(self.mesh.coords)

    def midsurface(self):

        """Displacement (u_r, u_z) of the midsurface at the meridian nodes, on the plane y = 0 (zeta = 1/2)."""

        u = self.solid.u
        P = self.points()
        sel = (self.j == 0) & np.isclose(self.zeta, 0.5)
        idx = np.flatnonzero(sel)
        idx = idx[np.argsort(self.i[idx])]
        r = np.hypot(P[idx, 0], P[idx, 1])
        ur = (u[idx, 0] * P[idx, 0] + u[idx, 1] * P[idx, 1]) / np.where(r > 0, r, 1.0)
        return ur, u[idx, 2]

    def stresses(self):

        """Stresses at the nodes (n_solid, 6) and their von Mises value."""

        s = self.solid.nodal(self.solid.stress() if self.sigma is None else self.sigma)
        return s, von_mises(s)

    def hoop_axial(self):

        """Hoop and axial stresses at the nodes (the stress tensor in the local frame: e_theta and the tangent of the meridian)."""

        s, _ = self.stresses()
        S = np.zeros((len(s), 3, 3))
        S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
        S[:, 0, 1] = S[:, 1, 0] = s[:, 3]
        S[:, 0, 2] = S[:, 2, 0] = s[:, 4]
        S[:, 1, 2] = S[:, 2, 1] = s[:, 5]
        hoop = np.einsum('ni,nij,nj->n', self.a_t, S, self.a_t)
        axial = np.einsum('ni,nij,nj->n', self.a_m, S, self.a_m)
        return hoop, axial


class WallWarpage3D(WallWarpage):

    """The wall of a Membrane3D (triangles of 6 nodes) on the mold as a thin solid of tet10: `layers` wedges across the thickness, each split
    into three tetrahedra. symmetry: the planes ('x', 'y', 'z': the coordinate that is zero) whose nodes are held in their normal direction
    (default: those on which the membrane has nodes within 1e-9 of the size of the part). The rest as WallWarpage: set_temperature,
    set_crystallinity (columns of WallThermal at the membrane nodes), set_orientation, solve, history."""

    def __init__(self, membrane, layers=2, E=1.0e9, nu=0.4, E_melt=1e-6, symmetry=None):
        from Source.Pre_processing.Elements import TET10_EDGES
        from Source.Pre_processing.Mesh import Element, Node
        if membrane.conn.shape[1] != 6:
            raise ValueError("WallWarpage3D necesita una Membrane3D de triángulos de 6 nodos.")
        self.membrane = membrane
        self.layers = int(layers)
        self.E, self.nu, self.E_melt = float(E), float(nu), float(E_melt)
        x = np.asarray(membrane.x, dtype=float)
        n, conn = len(x), np.asarray(membrane.conn)
        h = membrane.thickness()
        # unit normals at the nodes, towards the mold (the side of the volume sign)
        g = np.einsum('jka,ekd->ejda', membrane.dN_nodes, x[conn])
        nn = np.cross(g[..., 0], g[..., 1]) * membrane.sign
        nrm = np.zeros((n, 3))
        np.add.at(nrm, conn, nn / np.linalg.norm(nn, axis=-1)[..., None])
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        size = float(np.max(np.ptp(x, axis=0)))
        if symmetry is None:
            symmetry = [ax for a, ax in enumerate('xyz') if np.sum(np.abs(x[:, a]) < 1e-9 * size) >= 2]
        on_plane = {ax: np.abs(x[:, 'xyz'.index(ax)]) < 1e-9 * size for ax in symmetry}
        for ax, on in on_plane.items():                                           # the normal of a node on a plane of symmetry lies in it
            nrm[on, 'xyz'.index(ax)] = 0.0
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        levels = 2 * self.layers + 1
        self.i = np.tile(np.arange(n), levels)
        self.k = np.repeat(np.arange(levels), n)
        self.zeta = self.k / (levels - 1)
        P = x[self.i] + ((self.zeta - 0.5) * h[self.i])[:, None] * nrm[self.i]
        for ax, on in on_plane.items():
            P[on[self.i], 'xyz'.index(ax)] = 0.0

        def node(a, lev):
            return lev * n + a

        mids = {}
        for e in conn:
            for (a, b), mnode in zip(((0, 1), (1, 2), (2, 0)), e[3:]):
                mids[(e[a], e[b])] = mids[(e[b], e[a])] = mnode

        def mid(p, q):
            (a, la), (b, lb) = p, q
            return node(a, (la + lb) // 2) if a == b else node(mids[(a, b)], (la + lb) // 2)

        tets = []
        for e in conn:
            a, b, c = sorted(int(v) for v in e[:3])
            for lay in range(self.layers):
                lo, hi = 2 * lay, 2 * lay + 2
                for verts in (((a, lo), (b, lo), (c, lo), (c, hi)), ((a, lo), (b, lo), (b, hi), (c, hi)), ((a, lo), (a, hi), (b, hi), (c, hi))):
                    v = list(verts)
                    pts = np.array([P[node(*q)] for q in v])
                    if np.linalg.det(pts[1:] - pts[0]) < 0:
                        v[1], v[2] = v[2], v[1]
                    tets.append([node(*q) for q in v] + [mid(v[s], v[t]) for s, t in TET10_EDGES])
        mesh = Mesh()
        mesh.PD = 3
        mesh.meshType = ElementType.tetrahedron
        mesh.element_type = 'tet10'
        mesh.NL = [Node(id=q, coor=tuple(float(v) for v in p)) for q, p in enumerate(P)]
        mesh.EL = [Element(id=q, nodes=[mesh.NL[v] for v in row]) for q, row in enumerate(tets)]
        mesh.NoN, mesh.NoE = len(mesh.NL), len(mesh.EL)
        self.mesh = mesh
        self.solid = Elasticity(mesh, E=E, nu=nu)
        self.outer = self.k == levels - 1
        self.anchor = None
        self.symmetry_planes = tuple(symmetry)
        dofs = []
        for ax, on in on_plane.items():
            a = 'xyz'.index(ax)
            dofs.append(3 * np.flatnonzero(on[self.i]) + a)
        self.symmetry = np.unique(np.concatenate(dofs)).astype(int) if dofs else np.zeros(0, dtype=int)
        self.nrm = nrm
        self.T = None
        self.X = None
        self.eps_orientation = np.zeros((len(self.i), 6))
        self.sigma = None

    def set_orientation(self, recovery, conformation=None, G=None):

        """The recovery of the frozen orientation, as WallWarpage.set_orientation, from the pulled-back conformations of the Membrane3D (A, A33;
        or conformation=(A, A33) given) pushed forward to space at the current positions: c = F A F^T + A33 lambda_3^2 n n."""

        from Source.Physics.Membrane3D import _sym
        mb = self.membrane
        A, A33 = (mb.A, mb.A33) if conformation is None else conformation
        G = np.asarray(mb.law.G if G is None else G, dtype=float)
        x = np.asarray(mb.x)
        g = np.einsum('gka,ekd->egda', mb.dN, x[mb.conn])                          # (nel, ng, 3, 2)
        F = g @ mb.J0inv
        Cg = np.einsum('egda,egdb->egab', F, F)
        l3sq = 1.0 / np.linalg.det(Cg)
        nv = np.cross(g[..., 0], g[..., 1])
        nv /= np.linalg.norm(nv, axis=-1)[..., None]
        A2 = np.asarray(_sym(np.asarray(A)))                                          # (nel, ng, L, m, 2, 2)
        c = (np.einsum('egda,eglmab,egfb->eglmdf', F, A2, F)
             + (np.asarray(A33) * l3sq[:, :, None, None])[..., None, None] * np.einsum('egd,egf->egdf', nv, nv)[:, :, None, None])
        w, V = np.linalg.eigh(c)
        logc = np.einsum('...ab,...b,...cb->...ac', V, 0.5 * np.log(np.maximum(w, 1e-300)), V)
        L = np.einsum('m,eglmab->eglab', G, logc) / G.sum()                           # (nel, ng, L, 3, 3)
        L = L - np.trace(L, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) / 3.0
        Lv = np.stack([L[..., 0, 0], L[..., 1, 1], L[..., 2, 2], 2 * L[..., 0, 1], 2 * L[..., 0, 2], 2 * L[..., 1, 2]], axis=-1)
        N = np.abs(np.asarray(mb.N))
        num = np.zeros((mb.n,) + Lv.shape[2:])
        den = np.zeros(mb.n)
        for e, nodes in enumerate(mb.conn):
            num[nodes] += np.einsum('ga,glc->alc', N, Lv[e])
            den[nodes] += N.sum(axis=0)
        Ln = num / den[:, None, None]                                                  # (n, layers, 6)
        self.eps_orientation = -float(recovery) * np.stack([self._columns(Ln[:, :, q]) for q in range(6)], axis=-1)
        return self.eps_orientation

    def midsurface(self):

        """Displacement (n_membrane, 3) of the midsurface at the membrane nodes."""

        mid = self.k == self.layers
        out = np.zeros((self.membrane.n, 3))
        out[self.i[mid]] = self.solid.u[mid]
        return out

    def hoop_axial(self):
        raise NotImplementedError("WallWarpage3D: use stresses() (no axis of revolution).")
