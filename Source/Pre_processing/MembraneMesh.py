"""Surface meshes of triangles (3 or 6 nodes) for the 3D membrane (Source/Physics/Membrane3D.py) and its molds: a meridian revolved about the z
axis (a parison, a tube, a bottle) over the whole turn or a sector, an octant of a sphere, and a flat rectangle. Node order of tri6: the three
vertices, then the middle nodes of the edges 0-1, 1-2 and 2-0 (Source/Pre_processing/Elements.py). Each function returns (points (n, 3),
triangles (m, 3 or 6))."""

import numpy as np


def _grid_triangles(n_u, n_v, order, periodic_v=False):

    """Triangles of a structured grid of (order n_u + 1) x (order n_v + 1) points (index u * width + v; without the last column of v when
    periodic: it is the first one), two per cell, the cells split along the same diagonal."""

    width = order * n_v + (0 if periodic_v else 1)

    def idx(i, j):
        return i * width + (j % width if periodic_v else j)

    tris = []
    for a in range(n_u):
        for b in range(n_v):
            i, j = order * a, order * b
            if order == 1:
                tris.append([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)])
                tris.append([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)])
            else:
                tris.append([idx(i, j), idx(i + 2, j), idx(i + 2, j + 2), idx(i + 1, j), idx(i + 2, j + 1), idx(i + 1, j + 1)])
                tris.append([idx(i, j), idx(i + 2, j + 2), idx(i, j + 2), idx(i + 1, j + 1), idx(i + 1, j + 2), idx(i, j + 1)])
    return np.array(tris, dtype=int)


def revolve(R, Z, n_theta, order=2, theta0=0.0, theta1=2.0 * np.pi):

    """The meridian (R, Z) (order * n_s + 1 points, its middle nodes included for order 2) revolved from theta0 to theta1 in n_theta elements
    (the whole turn closes on itself). Points (x, y, z) = (R cos t, R sin t, Z). No point may be on the axis (use octant_sphere for a pole).
    Ordered as the meridian: from its first point to its last, so that a meridian from the bottom up with the inside towards the axis gives the
    normals (dx/du x dx/dv) towards the axis."""

    R, Z = np.asarray(R, dtype=float), np.asarray(Z, dtype=float)
    if np.any(R <= 0):
        raise ValueError("El meridiano no puede tocar el eje.")
    full = np.isclose(theta1 - theta0, 2.0 * np.pi)
    m = order * n_theta + (0 if full else 1)
    t = theta0 + (theta1 - theta0) * np.arange(m) / (order * n_theta)
    pts = np.stack([np.outer(R, np.cos(t)), np.outer(R, np.sin(t)), np.repeat(Z[:, None], m, axis=1)], axis=-1).reshape(-1, 3)
    n_s = (len(R) - 1) // order
    return pts, _grid_triangles(n_s, n_theta, order, periodic_v=full)


def octant_sphere(radius, n, order=2):

    """The octant x, y, z >= 0 of a sphere: the flat triangle with corners on the three axes divided in n x n and projected on the sphere
    (middle nodes too, so they are on it). Normals outwards."""

    k = order * n
    pts, index = [], {}
    for i in range(k + 1):
        for j in range(k + 1 - i):
            a, b = i / k, j / k
            p = np.array([1.0 - a - b, a, b])
            index[(i, j)] = len(pts)
            pts.append(radius * p / np.linalg.norm(p))
    tris = []
    o = order
    for i in range(0, k, o):
        for j in range(0, k - i, o):
            v0, v1, v2 = (i, j), (i + o, j), (i, j + o)
            if o == 1:
                tris.append([index[v0], index[v1], index[v2]])
            else:
                tris.append([index[v0], index[v1], index[v2], index[(i + 1, j)], index[(i + 1, j + 1)], index[(i, j + 1)]])
            if j + o <= k - i - o:
                w0, w1, w2 = (i + o, j), (i + o, j + o), (i, j + o)
                if o == 1:
                    tris.append([index[w0], index[w1], index[w2]])
                else:
                    tris.append([index[w0], index[w1], index[w2], index[(i + o, j + 1)], index[(i + 1, j + 2)], index[(i + 1, j + 1)]])
    return np.array(pts), np.array(tris, dtype=int)


def rectangle(origin, u, v, n_u, n_v):

    """A flat rectangle origin + s u + t v (s, t in [0, 1]) in n_u x n_v cells of two linear triangles, normals along u x v (for molds)."""

    o, u, v = (np.asarray(a, dtype=float) for a in (origin, u, v))
    s, t = np.meshgrid(np.linspace(0, 1, n_u + 1), np.linspace(0, 1, n_v + 1), indexing='ij')
    pts = o + s.reshape(-1, 1) * u + t.reshape(-1, 1) * v
    return pts, _grid_triangles(n_u, n_v, 1)


def merge(*parts):

    """One mesh of several (points, triangles) pairs (no node is shared)."""

    pts, tris, offset = [], [], 0
    for p, t in parts:
        pts.append(p)
        tris.append(t + offset)
        offset += len(p)
    return np.concatenate(pts), np.concatenate(tris)
