"""Numbers out of a solution: values at points, profiles along a line, histories, integrals and fluxes.

    from Source.Post_processing import Analysis

    Analysis.sample(model, 'T', [(0.2, 0.3), (0.5, 0.5)])        # field at points (NaN outside the mesh)
    s, values = Analysis.line(model, 'u', (0, 0.5), (1, 0.5))    # profile along a segment: s = distance from the first point
    t, values = Analysis.history(model, 'T', (0.5, 0.5))         # evolution at a point (every step of a transient solution)
    Analysis.integrate(model, 'T')                               # integral over the domain (or over region='nombre')
    Analysis.average(model, 'T')                                 # volume-weighted mean
    Analysis.boundary_integral(model, 'T', lambda x, y: x > 0.99)
    Analysis.flux(model, 'u', lambda x, y: x > 0.99)             # integral of u.n over a boundary: the flow rate through an outlet
    model.post.flux('u', 'salida')                               # the same from the model; a named group of an imported mesh works too

The first argument is a solved Model or a HeleShawFilling. Points are interpolated linearly on the corner simplices of the mesh (the
triangles of Mesh.plot_triangles in 2D, tetrahedra in 3D), so quadratic elements are sampled by their sub-triangles. Integrals use the
Gauss rule of the discretization, exact for the shape functions. In an axisymmetric model every integral and flux carries the factor
2 pi (the physical value over the body of revolution); 'measure' is then a volume or a lateral area. A boundary is what
Mesh.boundary_facets accepts (a selector function, the name of a group, None for the whole boundary) or a list of facets (node tuples).
"""

import numpy as np

from Source.Post_processing.Result import Result

_KUHN = np.array([(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)])   # a hex in 6 tetrahedra


# ----- locating points -----------------------------------------------------------------------------------------------

class Locator:

    """Finds the simplex that holds each point and its barycentric weights; built once per mesh (the bounding boxes and the inverse
    maps of every simplex)."""

    def __init__(self, mesh):

        from Source.Pre_processing.Elements import element_type_of

        coords = np.asarray(mesh.coords, dtype=float)
        kind = element_type_of(mesh)
        self.dimension = {'line2': 1, 'line3': 1}.get(kind) or (3 if kind in ('tet4', 'tet10', 'hex8', 'hex27') else 2)

        if self.dimension == 3:
            conn = np.asarray(mesh.conn, dtype=int)
            if kind in ('tet4', 'tet10'):
                simplices = conn[:, :4]
            else:
                simplices = conn[:, :8][:, _KUHN].reshape(-1, 4)
        elif self.dimension == 2:
            if coords.shape[1] == 3 and np.ptp(coords[:, 2]) > 1e-12 * max(np.ptp(coords, axis=0).max(), 1e-300):
                raise NotImplementedError("Puntos sobre una superficie en el espacio: use boundary_integral/integrate o un nodo.")
            simplices = mesh.plot_triangles()
        else:
            self._x = coords[:, 0]
            self._order = np.argsort(self._x)
            return

        d = self.dimension
        self.coords = coords[:, :d]
        self.simplices = np.asarray(simplices, dtype=int)
        vertices = self.coords[self.simplices]                                    # (m, d+1, d)
        self._origin = vertices[:, 0]
        edges = np.swapaxes(vertices[:, 1:] - vertices[:, :1], 1, 2)              # columns = edges from vertex 0
        determinant = np.linalg.det(edges)
        scale = np.abs(edges).max(axis=(1, 2))
        self._valid = np.abs(determinant) > 1e-12 * np.maximum(scale, 1e-300) ** d
        edges[~self._valid] = np.eye(d)
        self._inverse = np.linalg.inv(edges)
        self._low, self._high = vertices.min(axis=1), vertices.max(axis=1)
        self._tolerance = 1e-9 * max(np.ptp(self.coords, axis=0).max(), 1e-300)

    def locate(self, points):

        """(ids (n, k), weights (n, k)) of the vertices of the simplex of every point; ids -1 and NaN weights outside the mesh."""

        points = np.atleast_2d(np.asarray(points, dtype=float))
        d = self.dimension

        if points.shape[1] != d:
            raise ValueError(f"Los puntos deben tener {d} coordenadas (recibidos {points.shape[1]}).")

        if d == 1:
            x = points[:, 0]
            order = self._order
            nodes = order[np.clip(np.searchsorted(self._x[order], x) - 1, 0, len(order) - 2)]
            nxt = order[np.clip(np.searchsorted(self._x[order], x), 1, len(order) - 1)]
            ids = np.stack([nodes, nxt], axis=1)
            x0, x1 = self._x[ids[:, 0]], self._x[ids[:, 1]]
            t = (x - x0) / np.where(x1 > x0, x1 - x0, 1.0)
            weights = np.stack([1.0 - t, t], axis=1)
            outside = (x < self._x[order[0]] - 1e-12) | (x > self._x[order[-1]] + 1e-12)
            ids[outside], weights[outside] = -1, np.nan
            return ids, weights

        ids = np.full((len(points), d + 1), -1, dtype=int)
        weights = np.full((len(points), d + 1), np.nan)

        for i, point in enumerate(points):
            near = np.flatnonzero(np.all((point >= self._low - self._tolerance) & (point <= self._high + self._tolerance), axis=1)
                                  & self._valid)
            if near.size == 0:
                continue

            tail = np.einsum('mab,mb->ma', self._inverse[near], point - self._origin[near])
            bary = np.concatenate([1.0 - tail.sum(axis=1, keepdims=True), tail], axis=1)
            best = int(np.argmax(bary.min(axis=1)))
            if bary[best].min() >= -1e-9:
                ids[i], weights[i] = self.simplices[near[best]], bary[best]

        return ids, weights


def _locator(result):

    return result.cached('locator', lambda: Locator(result.mesh))


# ----- values at points, profiles and histories --------------------------------------------------------------------------

def sample(source, field, points, step=None, component='magnitude'):

    """Values of a field at points (n, dim) or one point (dim,); NaN outside the mesh. Returns (n,) (a number for one point)."""

    result = Result(source)
    single = np.ndim(points) == 1
    ids, weights = _locator(result).locate(points)
    values = result.field(field, step, component)
    out = np.where(ids[:, 0] >= 0, np.sum(values[np.maximum(ids, 0)] * weights, axis=1), np.nan)

    return float(out[0]) if single else out


def line(source, field, p0, p1, n=101, step=None, component='magnitude'):

    """Profile along the segment p0-p1 with n points: (s, values), s the distance from p0 (NaN where the segment leaves the mesh)."""

    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    t = np.linspace(0.0, 1.0, int(n))
    points = p0 + t[:, None] * (p1 - p0)

    return t * np.linalg.norm(p1 - p0), sample(source, field, points, step, component)


def history(source, field, point, component='magnitude'):

    """Evolution of a field at a point (coordinates) over the stored steps: (times, values). A steady solution gives times = [0] and
    one value. Raises if the point is outside the mesh."""

    result = Result(source)
    ids, weights = _locator(result).locate(np.atleast_2d(point))
    if ids[0, 0] < 0:
        raise ValueError(f"El punto {tuple(np.atleast_1d(point))} esta fuera de la malla.")

    series = result.series(field, component)                                  # (nodes, steps)
    values = np.einsum('k,ks->s', weights[0], series[ids[0]])
    times = result.times if result.times is not None else np.zeros(1)

    return np.asarray(times), values


# ----- integrals over the domain ------------------------------------------------------------------------------------------

def _revolution(result):
    return 2.0 * np.pi if result.axisymmetric else 1.0


def _region(result, region):

    mesh = result.mesh
    if region is None:
        return slice(None)
    if isinstance(region, str):
        if region not in mesh.regions:
            raise KeyError(f"La region {region!r} no existe en la malla (regiones: {sorted(mesh.regions)}).")
        return np.asarray(mesh.regions[region], dtype=int)

    return np.asarray(region, dtype=int)


def measure(source, region=None):

    """Length (1D), area (2D) or volume (3D) of the domain or of a region (name in mesh.regions, or element indices)."""

    result = Result(source)

    return float(result.discretization.detJw[_region(result, region)].sum() * _revolution(result))


def integrate(source, field, region=None, step=None, component='magnitude'):

    """Integral of a field over the domain or a region."""

    result = Result(source)
    disc = result.discretization
    where = _region(result, region)
    values = disc.interpolate(result.field(field, step, component))

    return float(np.sum(values[where] * disc.detJw[where]) * _revolution(result))


def average(source, field, region=None, step=None, component='magnitude'):

    """Mean of a field weighted by the measure of the domain or a region."""

    return integrate(source, field, region, step, component) / measure(source, region)


# ----- integrals over a boundary ------------------------------------------------------------------------------------------

def _facets(result, boundary):

    if boundary is None or callable(boundary) or isinstance(boundary, str):
        tuples = result.mesh.boundary_facets(boundary)
    else:
        tuples = list(boundary)

    if len(tuples) == 0:
        raise ValueError("La frontera no tiene facetas: revise el selector.")

    return result.discretization.facets(tuples)


def boundary_measure(source, boundary=None):

    """Length (2D), area (3D) of a boundary (the lateral area of revolution if the model is axisymmetric)."""

    result = Result(source)

    return float(_facets(result, boundary).detJw.sum() * _revolution(result))


def boundary_integral(source, field, boundary=None, step=None, component='magnitude'):

    """Integral of a field over a boundary."""

    result = Result(source)
    facets = _facets(result, boundary)
    values = result.field(field, step, component)
    at_points = np.einsum('qk,fk->fq', facets.N, values[facets.nodes])

    return float(np.sum(at_points * facets.detJw) * _revolution(result))


def flux(source, field, boundary=None, step=None):

    """Integral of v.n over a boundary for a vector field v, n the outward normal: positive out of the domain. With a velocity it
    is the volumetric flow rate through the boundary (negative at an inlet, zero over a closed boundary of an incompressible flow)."""

    result = Result(source)
    facets = _facets(result, boundary)
    vector = result.field(field, step, component=None)

    if vector.ndim != 2 or vector.shape[1] != facets.normals.shape[-1]:
        raise ValueError(f"flux necesita un campo vectorial de {facets.normals.shape[-1]} componentes; {field!r} no lo es.")

    at_points = np.einsum('qk,fkc->fqc', facets.N, vector[facets.nodes])

    return float(np.sum(np.sum(at_points * facets.normals, axis=-1) * facets.detJw) * _revolution(result))
