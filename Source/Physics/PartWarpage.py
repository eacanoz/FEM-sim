# Warpage of a part of any shape: the solid of a STEP file meshed in tetrahedra, with the temperature, the orientation of the fibres and so the stiffness
# and the shrinkage that the filling left in every layer of its walls. The filling works on the two skins of the solid (the dual domain,
# Source/Pre_processing/DualDomain.py): every node of a skin carries a column of cells from its wall (r = 1) to the midplane (r = 0) of the wall
# (Source/Physics/HeleShaw.py setThermal) with T and, with fibres, the orientation tensor of every cell. For each Gauss point of the volume mesh this
# module finds the nearest point of the skins (exactly: the closest point of the nearest triangles), its distance d to the skin and the thickness h of the wall
# there, takes r = 1 - 2 d / h and interpolates the columns of the three nodes of the triangle linearly in the plane and between the centres of the
# cells across r. What is sampled are the stiffness and the eigenstrain of every cell (Micromechanics.oriented_materials, from its orientation and from
# the PVT strain of its matrix), so the solid has, in every point, the material that its layer froze. Then Elasticity solves the free body.
#
# The temperature of the columns at the ejection comes from `cool_to_ejection` (both faces of a wall at the same temperature: each column, mirrored across
# the midplane, cools until the hottest core is at the ejection temperature, so that the thin walls end colder than the thick ones) or from
# `PartWarpage.cool_paired` (the two halves of the mold at different temperatures: the two skins of a wall are paired by the links of the dual
# domain, the column of the whole thickness is the opposite skin's column reversed followed by the own one, with its own face temperature at each
# end, and every skin keeps its half of the result). Not here yet: the packing pressure and the history of solidification inside the mold. SI units, T in C.

import numpy as np

from Source.Physics.Elasticity import Elasticity
from Source.Physics.Micromechanics import oriented_materials
from Source.Physics.Warpage import cool_columns, full_widths, mirror, shrinkage_strain


def volume_mesh_from_step(path, size, scale=1e-3, order=2):

    """The tetrahedra of the solid of a STEP (gmsh, OpenCASCADE): elements of edge `size` in the units of the file (gmsh reads STEP in mm), second order by
    default (tet10: a bending wall needs it), with the coordinates multiplied by `scale` (1e-3: to m). Returns a Source.Pre_processing.Mesh.Mesh."""

    import gmsh
    from Source.Pre_processing.Mesh import Mesh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(size))
        gmsh.option.setNumber("Mesh.MeshSizeMin", float(size) / 3.0)
        gmsh.model.mesh.generate(3)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        mesh = Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()
    for node in mesh.NL:
        node.coor = tuple(c * scale for c in node.coor)
    return mesh


def closest_on_triangles(P, A, B, C):

    """The closest point of the triangles (A, B, C) (m, 3) to the points P (m, 3), one triangle per point (Ericson, Real-Time Collision Detection 5.1.5):
    returns the barycentric weights (m, 3) of that point and the distance (m,)."""

    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = np.sum(ab * ap, axis=1), np.sum(ac * ap, axis=1)
    bp = P - B
    d3, d4 = np.sum(ab * bp, axis=1), np.sum(ac * bp, axis=1)
    cp = P - C
    d5, d6 = np.sum(ab * cp, axis=1), np.sum(ac * cp, axis=1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    m = len(P)
    w = np.zeros((m, 3))
    done = np.zeros(m, dtype=bool)

    def put(mask, wa, wb, wc):
        mask = mask & ~done
        w[mask] = np.column_stack([np.broadcast_to(wa, m), np.broadcast_to(wb, m), np.broadcast_to(wc, m)])[mask]
        done[mask] = True

    put((d1 <= 0) & (d2 <= 0), 1.0, 0.0, 0.0)                                                     # vertex A
    put((d3 >= 0) & (d4 <= d3), 0.0, 1.0, 0.0)                                                    # vertex B
    put((d6 >= 0) & (d5 <= d6), 0.0, 0.0, 1.0)                                                    # vertex C
    with np.errstate(divide='ignore', invalid='ignore'):
        t_ab = d1 / (d1 - d3)
        t_ac = d2 / (d2 - d6)
        t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1.0 - t_ab, t_ab, 0.0)                              # edge AB
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1.0 - t_ac, 0.0, t_ac)                              # edge AC
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), 0.0, 1.0 - t_bc, t_bc)                 # edge BC
        denom = 1.0 / (va + vb + vc)
        v, wv = vb * denom, vc * denom
        put(np.ones(m, dtype=bool), 1.0 - v - wv, v, wv)                                            # inside
    Q = w[:, 0:1] * A + w[:, 1:2] * B + w[:, 2:3] * C
    return w, np.linalg.norm(P - Q, axis=1)


class PartWarpage:

    """The warpage of the part of `dual` (a DualDomain) on the tetrahedra `mesh` (volume_mesh_from_step). locate() once; set_material(...) with the
    columns of the filling (or any); solve()."""

    def __init__(self, dual, mesh, candidates=12):
        self.dual = dual
        self.solid = Elasticity(mesh, E=1.0e9, nu=0.35)
        self.candidates = int(candidates)
        self._located = False

    # ----- where each Gauss point sits in the wall -----

    def node_thickness(self):

        """The thickness of the wall at each node of the skins: the mean of its triangles, weighted by their area."""

        d = self.dual
        X = d.xyz[d.conn]
        area = 0.5 * np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)
        num, den = np.zeros(len(d.xyz)), np.zeros(len(d.xyz))
        np.add.at(num, d.conn.ravel(), np.repeat(area * d.thickness, 3))
        np.add.at(den, d.conn.ravel(), np.repeat(area, 3))
        return num / np.maximum(den, 1e-300)

    def locate(self):

        """For every Gauss point of the volume mesh: the nearest skin triangle, the barycentric weights of its closest point, the distance to it, the
        thickness there and r = 1 - 2 d / h (1 at the wall of the skin, 0 at the midplane; a point farther than h / 2, in a corner, is the midplane)."""

        from scipy.spatial import cKDTree
        d = self.dual
        skins = np.isin(d.face, np.asarray(list(d.skins)))
        tri = np.flatnonzero(skins)
        corners = d.xyz[d.conn[tri]]                                                            # (m, 3, 3)
        centroid = corners.mean(axis=1)
        tree = cKDTree(centroid)
        pts = self.solid.disc.x_gp.reshape(-1, 3)
        k = min(self.candidates, len(tri))
        _, near = tree.query(pts, k=k)
        near = near.reshape(len(pts), k)
        best_d = np.full(len(pts), np.inf)
        best_t = np.zeros(len(pts), dtype=int)
        best_w = np.zeros((len(pts), 3))
        for j in range(k):
            c = corners[near[:, j]]
            w, dist = closest_on_triangles(pts, c[:, 0], c[:, 1], c[:, 2])
            better = dist < best_d
            best_d[better], best_t[better], best_w[better] = dist[better], near[better, j], w[better]
        self.tri = tri[best_t]                                                                   # the triangle of the dual domain
        self.weights = best_w
        self.distance = best_d
        nodes = d.conn[self.tri]
        self.thickness = np.sum(best_w * self.node_thickness()[nodes], axis=1)
        self.r = np.clip(1.0 - 2.0 * best_d / self.thickness, 0.0, 1.0)
        self._located = True
        return self

    def sample(self, values, edges):

        """Values of the cells of every node (n, ncells, ...) (the half gap, from the midplane r = 0 to the wall r = 1, the cells with the edges `edges` on (0, 1))
        at the Gauss points: linear in the plane over the triangle and between the centres of the cells across r. Returns (nel, ngp, ...)."""

        if not self._located:
            self.locate()
        values = np.asarray(values, dtype=float)
        edges = np.asarray(edges, dtype=float)
        centres = 0.5 * (edges[1:] + edges[:-1])
        j1 = np.clip(np.searchsorted(centres, self.r), 1, len(centres) - 1)
        j0 = j1 - 1
        t = np.clip((self.r - centres[j0]) / (centres[j1] - centres[j0]), 0.0, 1.0)
        nodes = self.dual.conn[self.tri]                                                         # (npts, 3)
        out = 0.0
        for a in range(3):
            va = values[nodes[:, a]]                                                             # (npts, ncells, ...)
            row = np.arange(len(nodes))
            pa = (1.0 - t).reshape((-1,) + (1,) * (values.ndim - 2)) * va[row, j0] + t.reshape((-1,) + (1,) * (values.ndim - 2)) * va[row, j1]
            out = out + self.weights[:, a].reshape((-1,) + (1,) * (values.ndim - 2)) * pa
        return out.reshape(self.solid.nel, self.solid.ngp, *values.shape[2:])

    # ----- the material -----

    def set_material(self, T_cells, edges, pvt, E_m, nu_m, E_f=72e9, nu_f=0.22, c=0.0, aspect=20.0, A_cells=None, T_room=25.0, eps_fibre=0.0,
                     pvt_is='matrix', fibre_alpha=None):

        """The stiffness and the eigenstrain of every cell from its temperature and the orientation tensors A_cells (n, ncells, 3, 3) (None: random fibres), the volume
        fraction c of fibres of aspect ratio `aspect` (c = 0: the matrix alone), sampled at the Gauss points of the solid. The strain of the fibre is eps_fibre, or
        fibre_alpha (T_room - T) if the expansion coefficient of the fibre is given (glass: 5e-6 1/K).
        pvt_is = 'matrix': the PVT law is that of the matrix, whose strain between T and T_room is the isotropic eigenstrain of the matrix.
        pvt_is = 'composite': the law is that of the filled grade (as the material files of the library are): the strain of the matrix is the one that gives the composite with
        random fibres, by this same model (Mori-Tanaka and the Rosen-Hashin shrinkage), the contraction that the law measures, eps_m = (eps_c - b eps_f) / a
        (Micromechanics.isotropic_shrinkage_coefficients); fibres that lie along a direction then contract less along it and more across it than the law says."""

        from Source.Physics.Micromechanics import isotropic_shrinkage_coefficients
        T_cells = np.asarray(T_cells, dtype=float)
        eps_f = (fibre_alpha * (T_room - T_cells)) if fibre_alpha is not None else eps_fibre
        eps_law = shrinkage_strain(pvt, T_cells, T_room)
        if pvt_is == 'composite':
            a, b = isotropic_shrinkage_coefficients(E_m, nu_m, E_f, nu_f, c, aspect)
            eps_m = (eps_law - b * eps_f) / a
        elif pvt_is == 'matrix':
            eps_m = eps_law
        else:
            raise ValueError("pvt_is: 'matrix' o 'composite'.")
        A = np.broadcast_to(np.eye(3) / 3.0, T_cells.shape + (3, 3)) if A_cells is None else np.asarray(A_cells, dtype=float)
        C, e = oriented_materials(E_m, nu_m, E_f, nu_f, c, aspect, eps_m, eps_f, A)
        self.solid.set_stiffness(self.sample(C, edges))
        self.solid.set_eigenstrain(self.sample(e, edges), at='gauss')
        return self

    def solve(self):
        return self.solid.solve()

    # ----- the two halves of the mold -----

    def node_normals(self):

        """The outward unit normal of every node of the skins (the mean of its skin triangles, weighted by area)."""

        d = self.dual
        skins = np.isin(d.face, np.asarray(list(d.skins)))
        X = d.xyz[d.conn[skins]]
        n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])                                       # |n| = 2 area; outward by the orientation of the dual domain
        out = np.zeros((len(d.xyz), 3))
        np.add.at(out, d.conn[skins].ravel(), np.repeat(n, 3, axis=0))
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-300)

    def face_temperatures(self, faces, default=None):

        """The temperature of the mold face against each node of the skins: `faces` is a dict {CAD face of the dual domain: T} (the nodes take the mean of
        their skin faces; the others `default`) or a function f(points (n, 3), outward normals (n, 3)) -> T (n,) (the side of the mold from the geometry)."""

        d = self.dual
        if callable(faces):
            return np.asarray(faces(d.xyz, self.node_normals()), dtype=float)
        num, cnt = np.zeros(len(d.xyz)), np.zeros(len(d.xyz))
        for f, T in faces.items():
            nodes = np.unique(d.conn[d.face == f].ravel())
            num[nodes] += T
            cnt[nodes] += 1
        if default is None and np.any(cnt == 0):
            raise ValueError("Hay nodos de las pieles sin temperatura de cara: dar todas las caras o un valor por omision.")
        out = np.full(len(d.xyz), np.nan if default is None else float(default))
        got = cnt > 0
        out[got] = num[got] / cnt[got]
        return out

    def opposite(self):

        """The skin point across the wall of every node: (the three nodes of its triangle (n, 3), its weights (n, 3)); the nodes without a link (the corners, the
        root of a rib) are their own opposite (a wall of two equal halves)."""

        d = self.dual
        n = len(d.xyz)
        nodes = np.repeat(np.arange(n)[:, None], 3, axis=1)
        w = np.zeros((n, 3))
        w[:, 0] = 1.0
        nodes[d.link_source] = d.link_nodes
        w[d.link_source] = d.link_weights
        return nodes, w

    def cool_paired(self, T_half, edges, thickness, rhocp, k, T_face, T_eject, htc=None, dt=0.05):

        """cool_to_ejection with the two faces of every wall at their own temperatures (T_face (n,): that of the mold face against each node). The column of the whole
        thickness of a node is the column of the opposite skin (at the linked point, from the first face) followed by its own, cooled between the temperature of the
        opposite face and its own; it stops when the hottest core is at T_eject. Returns the half columns of the nodes after it (n, ncells) and the time [s]."""

        T_half = np.asarray(T_half, dtype=float)
        nodes, w = self.opposite()
        T_opp = np.einsum('nk,nkc->nc', w, T_half[nodes])
        face_opp = np.einsum('nk,nk->n', w, np.asarray(T_face, dtype=float)[nodes])
        widths = full_widths(edges, np.asarray(thickness, dtype=float))
        nc = T_half.shape[1]
        full = np.concatenate([T_opp[:, ::-1], T_half], axis=1)
        T, t = cool_columns(full, widths, rhocp, k, face_opp, np.asarray(T_face, dtype=float), htc_a=htc, htc_b=htc, dt=dt,
                            until=lambda c: float(np.max(c[:, nc - 1:nc + 1])) <= T_eject)
        return T[:, nc:], t


def cool_to_ejection(T_half, edges, thickness, rhocp, k, T_wall, T_eject, htc=None, dt=0.05):

    """The columns T_half (n, ncells) of the nodes (the half gap, midplane first) of walls of the given thickness (n,) mirrored to the whole thickness and cooled
    by their two faces at T_wall (through htc) until the largest core temperature is at T_eject. Returns the half columns after it (n, ncells) and the
    time it took [s]."""

    n, nc = T_half.shape
    widths = full_widths(edges, np.asarray(thickness, dtype=float))
    T, t = cool_columns(mirror(T_half), widths, rhocp, k, T_wall, T_wall, htc_a=htc, htc_b=htc, dt=dt,
                        until=lambda c: float(np.max(c[:, nc - 1:nc + 1])) <= T_eject)
    return T[:, nc:], t
