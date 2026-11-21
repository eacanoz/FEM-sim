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
#
# The interpolation does not conserve integrals (mass, momentum) element by element: a field that is smooth on the scale of the mesh loses little
# (the error of linear interpolation, order h^2 for linear and h^3 for quadratic fields), and a conformation tensor that is nearly singular can leave
# the positive definite matrices. 2D only (plane or the meridian plane of an axisymmetric problem). The domain may have holes; every boundary edge
# must belong to a named group.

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
    if element.dim != 2:
        raise NotImplementedError("scaled_jacobian: solo mallas 2D.")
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
    n_vertices = 3 if element.name.startswith('tri') else 4
    v = np.array(mesh.coords[:, :2])[np.array(mesh.conn)[:, :n_vertices]]
    return np.linalg.norm(np.roll(v, -1, axis=1) - v, axis=-1).mean(axis=1)


# ----- remeshing -----

def _size_function(mesh, size, scale):

    """h(x, y): a number, the function given, or the sizes of the elements of the mesh interpolated from the closest ones."""

    if callable(size):
        return lambda x, y: scale * float(size(x, y))
    if size is not None:
        return lambda x, y: scale * float(size)

    centroids = np.array(mesh.coords[:, :2])[np.array(mesh.conn)].mean(axis=1)
    sizes = element_sizes(mesh)
    tree = cKDTree(centroids)

    def h(x, y):
        distance, idx = tree.query([x, y], k=min(3, len(sizes)))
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


# ----- transfer of fields -----

def locate(mesh, points, candidates=16):

    """(element, reference coordinates) of the elements of the 2D mesh that hold the points (n, 2): Newton on the isoparametric map of the closest
    elements by centroid; a point that is in none (outside the old boundary by a little) goes to the element where it lies least outside, with its
    reference coordinates put inside. Returns also the distance outside in reference units (0 inside)."""

    element = ELEMENTS[element_type_of(mesh)]
    dim = element.dim
    coords = np.array(mesh.coords[:, :dim], dtype=float)
    conn = np.array(mesh.conn)
    points = np.atleast_2d(np.asarray(points, dtype=float))
    simplex = element.name.startswith('tri')

    tree = cKDTree(coords[conn].mean(axis=1))
    k = min(candidates, len(conn))
    _, cand = tree.query(points, k=k)
    cand = cand.reshape(len(points), k)
    X = coords[conn[cand.ravel()]]                                                   # (P k, nne, dim)
    target = np.repeat(points, k, axis=0)
    xi = np.tile(np.asarray(element.nodes, dtype=float).mean(axis=0), (len(target), 1))

    for _ in range(30):
        N, dN = element.shape(xi)
        x = np.einsum('mk,mka->ma', N, X)
        J = np.einsum('mka,mkb->mab', X, dN)
        r = target - x
        step = np.einsum('mab,mb->ma', np.linalg.pinv(J), r)
        xi = np.clip(xi + step, -4.0, 4.0)
        if np.abs(step).max() < 1e-13:
            break

    if simplex:
        outside = np.maximum.reduce([-xi[:, 0], -xi[:, 1], xi.sum(axis=1) - 1.0, np.zeros(len(xi))])
    else:
        outside = np.maximum(np.abs(xi).max(axis=1) - 1.0, 0.0)
    outside = outside.reshape(len(points), k)
    best = np.argmin(outside, axis=1)
    rows = np.arange(len(points))
    elem = cand[rows, best]
    xi = xi.reshape(len(points), k, dim)[rows, best]
    distance = outside[rows, best]

    if simplex:                                                                      # inside the reference simplex
        xi = np.maximum(xi, 0.0)
        excess = np.maximum(xi.sum(axis=1) - 1.0, 0.0)
        xi = xi - 0.5 * excess[:, None]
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
