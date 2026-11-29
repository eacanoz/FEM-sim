# Shape quality of the elements of a mesh, 2D or 3D, any element of the code. The Jacobian ratio of MeshMotion.quality says how much the volume of an
# element changed, not whether its shape is still good: an affine shear keeps it at 1 while the angles close. These measure the shape:
#
#   scaled Jacobian at a vertex   det(e_1, ..., e_d) / (|e_1| ... |e_d|), e_i the edges that leave the vertex: 1 for an orthogonal corner, the sine of
#                                 the angle in 2D, 0.707 at the vertex of a regular tetrahedron (0.866 in an equilateral triangle), 0 for a
#                                 degenerate element and negative for an inverted one. The element takes the smallest over its vertices.
#   aspect ratio                  the longest edge over the shortest of the element (1 for a cube or a regular simplex).
#
# They use the straight chords between the vertices (the midside nodes of a quadratic element are not used).

import numpy as np

from Source.Pre_processing.Elements import ELEMENTS, element_type_of


def _vertex_neighbours(element):

    """(vertices, neighbours): the vertex nodes of the element, and for each the vertices at the other end of its edges, ordered so that the edge
    vectors are right-handed (positive determinant) in the reference element."""

    ref = np.asarray(element.nodes, dtype=float)
    mids = {int(node) for node, _ in element.linear_subspace}
    vertices = [k for k in range(element.n_nodes) if k not in mids]
    simplex = element.name.startswith(('tri', 'tet', 'line'))
    dim = element.dim
    neighbours = {}

    for v in vertices:
        others = [u for u in vertices if u != v and (simplex or np.count_nonzero(np.abs(ref[u] - ref[v]) > 1e-12) == 1)]
        if len(others) != dim:
            raise ValueError(f"Elemento {element.name}: el vertice {v} tiene {len(others)} aristas, no {dim}.")
        if np.linalg.det(np.array([ref[u] - ref[v] for u in others])) < 0.0:
            others[0], others[1] = others[1], others[0]
        neighbours[v] = others

    return vertices, neighbours


def shape_quality(mesh, coords=None):

    """{'scaled_jacobian': (nel,), 'aspect_ratio': (nel,)} of the elements of a 2D or 3D mesh on `coords` (default those of the mesh)."""

    element = ELEMENTS[element_type_of(mesh)]
    dim = element.dim

    if dim not in (2, 3):
        raise NotImplementedError("shape_quality: solo mallas 2D y 3D.")

    x = np.array(mesh.coords if coords is None else coords, dtype=float)[:, :dim]
    conn = np.array(mesh.conn, dtype=int)
    vertices, neighbours = _vertex_neighbours(element)

    scaled = np.full(len(conn), np.inf)
    longest, shortest = np.zeros(len(conn)), np.full(len(conn), np.inf)

    for v in vertices:
        edges = np.stack([x[conn[:, u]] - x[conn[:, v]] for u in neighbours[v]], axis=1)        # (nel, dim, dim): one edge per row
        lengths = np.linalg.norm(edges, axis=2)
        with np.errstate(invalid='ignore', divide='ignore'):
            value = np.linalg.det(edges) / np.prod(lengths, axis=1)
        scaled = np.minimum(scaled, np.where(np.isfinite(value), value, 0.0))
        longest, shortest = np.maximum(longest, lengths.max(axis=1)), np.minimum(shortest, lengths.min(axis=1))

    with np.errstate(divide='ignore'):
        aspect = np.where(shortest > 0.0, longest / shortest, np.inf)

    return {'scaled_jacobian': scaled, 'aspect_ratio': aspect}
