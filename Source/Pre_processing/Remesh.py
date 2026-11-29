# Remeshing of a 2D domain that has changed shape, and the transfer of the fields to the new mesh (docs/PLAN_MALLA_MOVIL.md, phase 5).
#
# When the nodes have moved so much that the elements are distorted (Source/Simulation/MeshMotion.py cannot follow, or the quality of the mesh falls
# below what the solution needs), the domain is meshed again from its current boundary and the fields are interpolated from the old mesh:
#
#   remesh_2d(mesh, size)       a new Mesh (gmsh) of the domain whose boundary is that of `mesh`: every named group of the boundary (mesh.groups, the
#                               physical groups of the imported mesh) becomes a curve through its nodes (a line if they are collinear, else a spline)
#                               with the same name, so the conditions of the model are set again by name on the new mesh. The element size follows
#                               the old mesh (or `size`: a number or a function of x, y); triangles or quadrilaterals, linear or quadratic as before.
#   locate(mesh, points)        the element of the mesh that holds every point and its reference coordinates (Newton on the isoparametric map; the
#                               points that fall outside, like those of a boundary that was re-drawn, are put on the closest element).
#   transfer(mesh, fields, new) the nodal fields (n_nodes, ...) interpolated with the shape functions of the old elements at the nodes of the new mesh.
#   scaled_jacobian(mesh)       sin of the angle at the corners of every element, the measure of when to remesh (1: right angles, 0: degenerate).
#   remesh_3d(mesh, size)       the same for a 3D mesh (tetrahedra, linear or quadratic): the boundary faces of every named group (mesh.groups) are a
#                               discrete surface of gmsh, re-parametrized and meshed again, and the volume they close is filled with tetrahedra.
#                               The shells that are not the largest are cavities. A group that is not a topological disk may be cut by gmsh into
#                               several surfaces (all keep the name); the sharp edges between groups are kept because a group is never merged
#                               with another. The sizes follow the old mesh or `size(x, y, z)`; the volume is that of the re-parametrized
#                               surface (the error of the old facets, h^2 on a curved wall). locate and transfer work in 2D and 3D.
#
# The interpolation does not conserve integrals (mass, momentum) element by element: a field that is smooth on the scale of the mesh loses little
# (the error of linear interpolation, order h^2 for linear and h^3 for quadratic fields), and a conformation tensor that is nearly singular can leave
# the positive definite matrices. remesh_2d: plane or the meridian plane of an axisymmetric problem, the domain may have holes. remesh_3d: one region.
# Every boundary edge (face) must belong to a named group.

import numpy as np
from scipy.spatial import cKDTree

from Source.Pre_processing.Elements import ELEMENTS, element_type_of
from Source.Pre_processing.Mesh import Mesh


# ----- boundary of the mesh -----

def boundary_chains(mesh):

    """The boundary of a 2D mesh as chains [(group name, ordered node ids with the midside nodes between the vertices)] from its named groups."""

    chains = []
    for name, edges in mesh.groups.items():
        edges = [tuple(int(n) for n in e) for e in edges]
        at = {}
        for i, e in enumerate(edges):
            at.setdefault(e[0], []).append(i)
            at.setdefault(e[-1], []).append(i)
        used = np.zeros(len(edges), dtype=bool)
        starts = [v for v, lst in at.items() if len(lst) == 1]
        if not starts and edges:                                       # a closed loop: cut in two curves at its first and middle nodes
            chain, vertex = [edges[0][0]], edges[0][0]
            used[:] = False
            while True:
                nxt = [i for i in at[vertex] if not used[i]]
                if not nxt:
                    break
                i = nxt[0]
                used[i] = True
                forward = edges[i] if edges[i][0] == vertex else edges[i][::-1]
                chain += list(forward[1:])
                vertex = forward[-1]
            vertices = [k for k, n in enumerate(chain) if n in at]       # the vertices (not the midside nodes) in the chain
            cut = vertices[len(vertices) // 2]
            chains += [(name, chain[:cut + 1]), (name, chain[cut:])]
            continue
        for start in starts:
            if used[at[start][0]]:
                continue
            chain, vertex = [start], start
            while True:
                nxt = [i for i in at[vertex] if not used[i]]
                if not nxt:
                    break
                i = nxt[0]
                used[i] = True
                e = edges[i]
                forward = e if e[0] == vertex else e[::-1]
                chain += list(forward[1:])
                vertex = forward[-1]
            chains.append((name, chain))
        if not np.all(used):
            raise ValueError(f"El grupo '{name}' tiene tramos que no se pueden encadenar.")

    return chains


def scaled_jacobian(mesh, coords=None):

    """The smallest sin of the angle at the vertices of every element (n_elements,) of a 2D mesh of triangles or quadrilaterals, on the coordinates
    (default those of the mesh). 1 for right angles in a quadrilateral (0.87 for an equilateral triangle); 0 for a degenerate element and
    negative for an inverted one (the elements are counter-clockwise)."""

    element = ELEMENTS[element_type_of(mesh)]
    if element.dim == 3:                                                           # the scaled Jacobian of Quality.py (0.707 for a regular tetrahedron)
        from Source.Pre_processing.Quality import shape_quality
        return shape_quality(mesh, coords)['scaled_jacobian']
    if element.dim != 2:
        raise NotImplementedError("scaled_jacobian: solo mallas 2D y 3D.")
    coords = np.array(mesh.coords[:, :2] if coords is None else coords, dtype=float)
    n_vertices = 3 if element.name.startswith('tri') else 4
    v = coords[np.array(mesh.conn)[:, :n_vertices]]                                  # (nel, nv, 2)
    nxt, prv = np.roll(v, -1, axis=1) - v, np.roll(v, 1, axis=1) - v
    cross = nxt[..., 0] * prv[..., 1] - nxt[..., 1] * prv[..., 0]
    sin = cross / (np.linalg.norm(nxt, axis=-1) * np.linalg.norm(prv, axis=-1))          # counter-clockwise: positive
    return sin.min(axis=1)


def element_sizes(mesh):

    """Mean edge length of every element (n_elements,), from its vertices."""

    element = ELEMENTS[element_type_of(mesh)]
    if element.dim == 3:
        from Source.Pre_processing.Quality import _vertex_neighbours
        x, conn = np.array(mesh.coords, dtype=float)[:, :3], np.array(mesh.conn, dtype=int)
        vertices, neighbours = _vertex_neighbours(element)
        return np.mean([np.linalg.norm(x[conn[:, u]] - x[conn[:, v]], axis=1) for v in vertices for u in neighbours[v]], axis=0)
    n_vertices = 3 if element.name.startswith('tri') else 4
    v = np.array(mesh.coords[:, :2])[np.array(mesh.conn)[:, :n_vertices]]
    return np.linalg.norm(np.roll(v, -1, axis=1) - v, axis=-1).mean(axis=1)


# ----- remeshing -----

def _size_function(mesh, size, scale):

    """h(x, y) (h(x, y, z) in 3D): a number, the function given, or the sizes of the elements of the mesh interpolated from the closest ones."""

    dim = ELEMENTS[element_type_of(mesh)].dim
    if callable(size):
        return lambda *x: scale * float(size(*x[:dim]))
    if size is not None:
        return lambda *x: scale * float(size)

    centroids = np.array(mesh.coords[:, :dim])[np.array(mesh.conn)].mean(axis=1)
    sizes = element_sizes(mesh)
    tree = cKDTree(centroids)

    def h(*x):
        distance, idx = tree.query(x[:dim], k=min(3, len(sizes)))
        weight = 1.0 / (np.atleast_1d(distance) + 1e-12)
        return scale * float(np.sum(weight * sizes[np.atleast_1d(idx)]) / weight.sum())

    return h


def remesh_2d(mesh, size=None, scale=1.0, order=None, smoothing=2):

    """A new mesh of the domain that `mesh` bounds now (its coordinates are the current ones), with the same named boundary groups. size: the element
    size, a number or h(x, y); default: that of the old mesh around each point, times `scale`. order: 1 or 2 (default: that of the mesh)."""

    import gmsh

    element = ELEMENTS[element_type_of(mesh)]
    if element.dim != 2:
        raise NotImplementedError("remesh_2d: solo mallas 2D.")
    quads = element.name.startswith('quad')
    order = (2 if element.linear_subspace else 1) if order is None else int(order)
    xy = np.array(mesh.coords[:, :2], dtype=float)
    chains = boundary_chains(mesh)
    if not chains:
        raise ValueError("La malla no tiene grupos de contorno con nombre: no se puede remallar (importe una malla con grupos fisicos).")
    h = _size_function(mesh, size, scale)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        geo = gmsh.model.geo
        point = {}

        def at(node):
            if node not in point:
                point[node] = geo.addPoint(float(xy[node, 0]), float(xy[node, 1]), 0.0, 1.0)
            return point[node]

        curves, names, ends = [], {}, []
        for name, chain in chains:
            p = xy[chain]
            span = np.linalg.norm(p[-1] - p[0])
            direction = (p[-1] - p[0]) / max(span, 1e-300)
            off = np.abs((p - p[0]) @ np.array([-direction[1], direction[0]]))
            if off.max() < 1e-9 * max(span, 1e-300):
                tag = geo.addLine(at(chain[0]), at(chain[-1]))
            else:
                tag = geo.addSpline([at(n) for n in chain])
            curves.append(tag)
            names.setdefault(name, []).append(tag)
            ends.append((chain[0], chain[-1]))

        # loops: the chains that share end nodes
        parent = list(range(len(curves)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        owner = {}
        for i, (a, b) in enumerate(ends):
            for node in (a, b):
                if node in owner:
                    parent[find(i)] = find(owner[node])
                else:
                    owner[node] = i
        loops = {}
        for i, tag in enumerate(curves):
            loops.setdefault(find(i), []).append(tag)
        for i, tags in loops.items():
            members = [k for k in range(len(curves)) if find(k) == i]
            counts = {}
            for k in members:
                for node in ends[k]:
                    counts[node] = counts.get(node, 0) + 1
            if any(c != 2 for c in counts.values()):
                raise ValueError("El contorno de la malla no forma lazos cerrados con los grupos con nombre: hay aristas fuera de grupo.")

        def extent(tags):                                                           # area of the bounding box of the loop
            p = np.vstack([xy[chains[j][1]] for j in range(len(curves)) if curves[j] in tags])
            return float(np.prod(np.ptp(p, axis=0)))

        ordered = sorted(loops.values(), key=extent, reverse=True)                 # the largest is the outer boundary, the others holes
        loop_tags = [geo.addCurveLoop(tags, reorient=True) for tags in ordered]
        surface = geo.addPlaneSurface(loop_tags)
        geo.synchronize()
        for name, tags in names.items():
            gmsh.model.addPhysicalGroup(1, tags, name=name)

        for option in ("Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature", "Mesh.MeshSizeExtendFromBoundary"):
            gmsh.option.setNumber(option, 0)
        gmsh.model.mesh.setSizeCallback(lambda dim, tag, x, y, z, lc: h(x, y))
        if quads:
            gmsh.option.setNumber("Mesh.RecombineAll", 1)
            gmsh.option.setNumber("Mesh.Algorithm", 8)
        gmsh.model.mesh.generate(2)
        for _ in range(int(smoothing)):
            gmsh.model.mesh.optimize("Laplace2D")
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()


def _surface_triangles(mesh):

    """{group name: [(n0, n1, n2)]} the boundary faces of every group as triangles on their vertices (a quadrilateral is cut along its shorter
    diagonal); checks that the groups are the whole outer boundary (a mesh without groups gives one, 'boundary')."""

    from Source.Simulation.Discretization import outer_facets

    element = ELEMENTS[element_type_of(mesh)]
    x = np.array(mesh.coords, dtype=float)[:, :3]
    outer = outer_facets(np.array(mesh.conn), element)
    groups = mesh.groups or {'boundary': [ids for _, ids in outer]}
    out, count = {}, 0
    for name, faces in groups.items():
        tris = []
        for f in faces:
            if len(f) in (3, 6):
                tris.append((f[0], f[1], f[2]))
            else:
                a, b = np.linalg.norm(x[f[0]] - x[f[2]]), np.linalg.norm(x[f[1]] - x[f[3]])
                tris += [(f[0], f[1], f[2]), (f[0], f[2], f[3])] if a <= b else [(f[0], f[1], f[3]), (f[1], f[2], f[3])]
        out[name] = tris
        count += len(faces)
    if count != len(outer):
        raise ValueError("Hay caras del contorno fuera de los grupos con nombre (o repetidas): no se puede remallar.")
    return out


def remesh_3d(mesh, size=None, scale=1.0, order=None, angle=40.0, optimize=True):

    """A new tetrahedral mesh of the 3D domain that `mesh` bounds now (its coordinates are the current ones), with the same named boundary groups
    (and its region, when it has one). size: the element size, a number or h(x, y, z); default: that of the old mesh around each point, times
    `scale`. order: 1 or 2 (default: that of the mesh). angle: the dihedral angle (degrees) over which gmsh cuts a surface to parametrize it.
    optimize: the Netgen optimization of gmsh on the tetrahedra (raises the worst scaled Jacobian from ~0.05 to ~0.15-0.2)."""

    import gmsh

    element = ELEMENTS[element_type_of(mesh)]
    if element.dim != 3:
        raise NotImplementedError("remesh_3d: solo mallas 3D.")
    if len(mesh.regions) > 1:
        raise NotImplementedError("remesh_3d: una sola region (las interfaces entre regiones no se conservan).")
    order = (2 if element.linear_subspace else 1) if order is None else int(order)
    x = np.array(mesh.coords, dtype=float)[:, :3]
    triangles = _surface_triangles(mesh)
    h = _size_function(mesh, size, scale)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        used = sorted({n for tris in triangles.values() for f in tris for n in f})
        tag = {n: i + 1 for i, n in enumerate(used)}
        owner, probe = set(), []                                                    # one discrete surface per group; a node is listed in one only
        for i, (name, tris) in enumerate(triangles.items(), 1):
            gmsh.model.addDiscreteEntity(2, i, [])
            new = sorted({n for f in tris for n in f if n not in owner})
            owner.update(new)
            gmsh.model.mesh.addNodes(2, i, [tag[n] for n in new], x[new].ravel())
            gmsh.model.mesh.addElementsByType(i, 2, [], [tag[n] for f in tris for n in f])
            probe.append((name, x[np.array(tris)].mean(axis=1)))
        gmsh.model.mesh.classifySurfaces(float(angle) * np.pi / 180.0, True, True, np.pi)
        gmsh.model.mesh.createGeometry()

        # the group of every surface that gmsh made: the one of the closest face centroids of the old mesh
        tree = cKDTree(np.vstack([p for _, p in probe]))
        group_of = np.concatenate([[k] * len(p) for k, (_, p) in enumerate(probe)])
        surfaces = [t for _, t in gmsh.model.getEntities(2)]
        names = {}
        node_tags, node_xyz, _ = gmsh.model.mesh.getNodes()
        lookup = dict(zip((int(t) for t in node_tags), np.asarray(node_xyz).reshape(-1, 3)))
        for s in surfaces:
            _, _, nodes = gmsh.model.mesh.getElements(2, s)
            tri = np.asarray(nodes[0], dtype=int).reshape(-1, 3)
            centroids = np.array([np.mean([lookup[int(t)] for t in row], axis=0) for row in tri])
            votes = group_of[tree.query(centroids)[1]]
            names.setdefault(probe[int(np.bincount(votes).argmax())][0], []).append(s)

        # shells: the surfaces that share curves; the one with the largest box is the outer boundary, the others cavities
        parent = {s: s for s in surfaces}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        by_curve = {}
        for s in surfaces:
            for _, c in gmsh.model.getBoundary([(2, s)], combined=False, oriented=False):
                if abs(c) in by_curve:
                    parent[find(s)] = find(by_curve[abs(c)])
                else:
                    by_curve[abs(c)] = s
        shells = {}
        for s in surfaces:
            shells.setdefault(find(s), []).append(s)

        def extent(ss):
            box = np.array([gmsh.model.getBoundingBox(2, s) for s in ss])
            return float(np.prod(box[:, 3:].max(axis=0) - box[:, :3].min(axis=0)))

        ordered = sorted(shells.values(), key=extent, reverse=True)
        geo = gmsh.model.geo
        volume = geo.addVolume([geo.addSurfaceLoop(ss) for ss in ordered])
        geo.synchronize()
        for name, ss in names.items():
            gmsh.model.addPhysicalGroup(2, ss, name=name)
        for name in mesh.regions:
            gmsh.model.addPhysicalGroup(3, [volume], name=name)

        for option in ("Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature", "Mesh.MeshSizeExtendFromBoundary"):
            gmsh.option.setNumber(option, 0)
        gmsh.model.mesh.setSizeCallback(lambda dim, t, px, py, pz, lc: h(px, py, pz))
        if optimize:                                                                 # the optimization that gmsh runs inside generate: Netgen, threshold 0.7
            gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
            gmsh.option.setNumber("Mesh.OptimizeThreshold", 0.7)
        gmsh.model.mesh.generate(3)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()


# ----- transfer of fields -----

def locate(mesh, points, candidates=16):

    """(element, reference coordinates) of the elements of the 2D or 3D mesh that hold the points (n, dim): Newton on the isoparametric map of the closest
    elements by centroid; a point that is in none (outside the old boundary by a little) goes to the element where it lies least outside, with its
    reference coordinates put inside. Returns also the distance outside in reference units (0 inside)."""

    element = ELEMENTS[element_type_of(mesh)]
    dim = element.dim
    coords = np.array(mesh.coords[:, :dim], dtype=float)
    conn = np.array(mesh.conn)
    points = np.atleast_2d(np.asarray(points, dtype=float))
    simplex = element.name.startswith(('tri', 'tet'))

    tree = cKDTree(coords[conn].mean(axis=1))
    center = np.asarray(element.nodes, dtype=float).mean(axis=0)

    def search(pts, k):                                                              # (element, raw reference coordinates, distance outside)
        _, cand = tree.query(pts, k=k)
        cand = cand.reshape(len(pts), k)
        X = coords[conn[cand.ravel()]]                                               # (P k, nne, dim)
        target = np.repeat(pts, k, axis=0)
        xi = np.tile(center, (len(target), 1))
        for _ in range(30):
            N, dN = element.shape(xi)
            x = np.einsum('mk,mka->ma', N, X)
            J = np.einsum('mka,mkb->mab', X, dN)
            step = np.einsum('mab,mb->ma', np.linalg.pinv(J), target - x)
            xi = np.clip(xi + step, -4.0, 4.0)
            if np.abs(step).max() < 1e-13:
                break
        if simplex:
            outside = np.maximum.reduce([*(-xi[:, a] for a in range(dim)), xi.sum(axis=1) - 1.0, np.zeros(len(xi))])
        else:
            outside = np.maximum(np.abs(xi).max(axis=1) - 1.0, 0.0)
        outside = outside.reshape(len(pts), k)
        best = np.argmin(outside, axis=1)
        rows = np.arange(len(pts))
        return cand[rows, best], xi.reshape(len(pts), k, dim)[rows, best], outside[rows, best]

    k = min(candidates, len(conn))
    elem, xi, distance = search(points, k)
    for factor in (4, 16):                                                           # stretched elements: their centroids are not the closest ones
        lost = np.flatnonzero(distance > 1e-9)
        if len(lost) == 0 or k >= len(conn):
            break
        k = min(candidates * factor, len(conn))
        e2, x2, d2 = search(points[lost], k)
        better = d2 < distance[lost]
        elem[lost[better]], xi[lost[better]], distance[lost[better]] = e2[better], x2[better], d2[better]

    if simplex:                                                                      # inside the reference simplex
        xi = np.maximum(xi, 0.0)
        excess = np.maximum(xi.sum(axis=1) - 1.0, 0.0)
        xi = xi - excess[:, None] / dim
        xi = np.maximum(xi, 0.0)
    else:
        xi = np.clip(xi, -1.0, 1.0)

    return elem, xi, distance


def transfer(mesh, fields, new_mesh, located=None):

    """The nodal fields {name: (n_nodes, ...)} of `mesh` interpolated at the nodes of `new_mesh`. located: the result of locate(mesh, new nodes), when
    it is used for several transfers. Returns {name: (n_new_nodes, ...)}."""

    element = ELEMENTS[element_type_of(mesh)]
    if located is None:
        located = locate(mesh, np.array(new_mesh.coords[:, :element.dim]))
    elem, xi, _ = located
    N, _ = element.shape(xi)
    conn = np.array(mesh.conn)[elem]
    return {name: np.einsum('pk,pk...->p...', N, np.asarray(values, dtype=float)[conn]) for name, values in fields.items()}
