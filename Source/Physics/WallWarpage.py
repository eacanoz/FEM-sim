# Shrinkage and warpage of a blown part after it leaves the mold (stage S6 of docs/PLAN_SOPLADO.md). The wall of an axisymmetric membrane
# (Membrane.py) at the ejection, its midsurface on the mold with the thickness h of every node and the temperature across it (the columns of
# WallThermal), becomes a thin 3D solid: the meridian revolved over a sector and pushed out along its normal by +-h/2, quadratic hexahedra
# (hex27: a box mesh of Source/Pre_processing/Mesh.py generate3DMesh whose nodes are moved onto the wall, so the connectivity is that of gmsh),
# the nodes of the box along the meridian matching those of the membrane. As in Source/Physics/Warpage.py the wall is taken as stress-free at the
# ejection (the hot layers have relaxed) and every layer wants to contract, the same in every direction, by the change of its specific volume from
# its temperature to room temperature (Warpage.shrinkage_strain of a Tait PVT law, or any function eps(T)). The free part (Elasticity, linear,
# isotropic: the cold solid) cannot give every layer its own contraction: what is left are its warpage and its residual stresses.
#
# Symmetry: a sector from theta = 0 to pi/2 holds u_y on the plane y = 0 and u_x on x = 0; one node (the middle of the meridian) is held
# in z (the translation along the axis); the rest of the rigid motion is taken by the symmetry planes. Not here: the shrinkage of the
# molecular orientation (anisotropic, from the conformation of the melt), the crystallinity of each layer, the stresses built up inside the mold
# before the ejection, the 3D membrane (Membrane3D, triangles: it needs wedge elements). SI units, T in C.

import numpy as np

from Source.Physics.Elasticity import Elasticity, isotropic_strain, von_mises
from Source.Physics.Warpage import shrinkage_strain
from Source.Pre_processing.Mesh import Mesh
from Source.enums import ElementType


def meridian_normals(x, conn):

    """Unit normals of the meridian (r, z) at its nodes, away from the axis for a meridian going up (the side of the mold): the tangent turned
    by -90 degrees, (dz, -dr), the mean of the elements that share the node."""

    n = np.zeros_like(x)
    for nodes in conn:
        t = x[nodes[-1]] - x[nodes[0]]
        n[nodes] += np.array([t[1], -t[0]]) / np.linalg.norm(t)
    return n / np.linalg.norm(n, axis=1)[:, None]


class WallWarpage:

    """The wall of `membrane` (an axisymmetric membrane of order 2 at the ejection) as a thin solid of hex27: n_theta elements over the quarter
    (theta1 = pi/2, the planes x = 0 and y = 0 of symmetry), `layers` elements across the thickness, Young's modulus E [Pa] and Poisson's ratio nu of the cold solid.
    set_temperature(T_columns) and shrinkage (a TaitPVT or a function eps(T)) give the eigenstrain; solve() the displacement."""

    def __init__(self, membrane, n_theta=4, theta1=np.pi / 2, layers=2, E=1.0e9, nu=0.4):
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
        self.i, self.j, self.zeta = i, j, zeta + 0.5                             # meridian node, around, and 0 (inside) to 1 (mold side)
        self.solid = Elasticity(mesh, E=E, nu=nu)
        self.solid.fix(np.flatnonzero(j == 0), [1])                              # the plane y = 0
        self.solid.fix(np.flatnonzero(j == gy - 1), [0])                         # the plane x = 0
        self.anchor = int(np.flatnonzero((i == ns) & (j == 0) & (k == self.layers))[0])   # the middle of the meridian: no translation along z
        self.solid.fix(self.anchor, [2])
        self.T = None

    def set_temperature(self, T_columns):

        """Temperatures at the ejection: (n_membrane, cells) columns of WallThermal (cell 0 inside), interpolated across the thickness at the
        nodes of the solid; or one value per membrane node; or a number."""

        T = np.asarray(T_columns, dtype=float)
        if T.ndim == 0:
            self.T = np.full(len(self.i), float(T))
        elif T.ndim == 1:
            self.T = T[self.i]
        else:
            m = T.shape[1]
            centres = (np.arange(m) + 0.5) / m
            self.T = np.array([np.interp(f, centres, T[a]) for a, f in zip(self.i, self.zeta)])
        return self.T

    def solve(self, shrinkage, T_room=25.0):

        """Displacement (n_solid, 3) after cooling to T_room: shrinkage a TaitPVT (Warpage.shrinkage_strain) or a function eps(T) (negative:
        contraction)."""

        if self.T is None:
            raise ValueError("Falta set_temperature.")
        eps = shrinkage_strain(shrinkage, self.T, T_room) if hasattr(shrinkage, 'specific_volume') else np.asarray(shrinkage(self.T), dtype=float)
        self.eps = eps
        self.solid.set_eigenstrain(np.stack([isotropic_strain(e) for e in eps]), at='nodes')
        return self.solid.solve()

    # ----- results -----

    def points(self):
        return np.asarray(self.mesh.coords)

    def midsurface(self):

        """Displacement (u_r, u_z) of the midsurface at the meridian nodes, on the plane y = 0 (the mean over the layers at zeta = 1/2)."""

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

        s = self.solid.nodal(self.solid.stress())
        return s, von_mises(s)

    def hoop_axial(self):

        """Hoop and axial stresses at the nodes (the stress tensor in the local frame: e_theta and the tangent of the meridian)."""

        s, _ = self.stresses()
        P = self.points()
        th = np.arctan2(P[:, 1], P[:, 0])
        S = np.zeros((len(P), 3, 3))
        S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
        S[:, 0, 1] = S[:, 1, 0] = s[:, 3]
        S[:, 0, 2] = S[:, 2, 0] = s[:, 4]
        S[:, 1, 2] = S[:, 2, 1] = s[:, 5]
        eth = np.column_stack([-np.sin(th), np.cos(th), np.zeros_like(th)])
        x = np.asarray(self.membrane.x)
        nrm = meridian_normals(x, self.membrane.conn)[self.i]
        tm = np.column_stack([-nrm[:, 1] * np.cos(th), -nrm[:, 1] * np.sin(th), nrm[:, 0]])   # the meridian tangent (dr, dz) = (-n_z, n_r)
        hoop = np.einsum('ni,nij,nj->n', eth, S, eth)
        axial = np.einsum('ni,nij,nj->n', tm, S, tm)
        return hoop, axial
