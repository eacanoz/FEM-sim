"""Mixing analysis: particles carried by a flow and the measures of distributive and dispersive mixing (plan D3 of
docs/PLAN_DOMINIOS_MOVILES.md, theory in docs/fisicas/analisis_mezcla.md).

    from Source.Post_processing import Mixing

    flow = Mixing.FlowHistory.from_sweep(model, sweep, period=T)        # u(x, t) of a quasi-steady sweep that repeats every T
    x0 = Mixing.seed_points(model, 2000)                                 # random points in the fluid, outside the moving parts
    tracks = Mixing.track(flow, x0, t_end=10 * T, dt=T / 100, save_every=10)
    Mixing.segregation(tracks.positions[-1], x0[:, 0] < 0)               # intensity, entropy index, scale of segregation
    tracks.log_stretch[-1]                                               # ln of the stretch of a material line on each particle
    Mixing.flow_type(model.mesh, u)                                      # lambda = |D| / (|D| + |W|): 0 rotation, 0.5 shear, 1 elongation

    x0, w = Mixing.inlet_particles(model, 'entrada', 1000)              # released at an inlet, weighted with the flow rate
    tracks = Mixing.track(Mixing.FlowHistory.from_model(model), x0, t_end=..., dt=..., weights=w)
    tracks.residence_time()                                              # E(t), F(t), mean and variance of the residence time

The velocity is interpolated linearly on the corner simplices of the mesh (as Analysis.sample) and linearly in time between the
stored fields; its gradient is the one of that interpolation, constant on each simplex. Paths are integrated with the classical
Runge-Kutta of 4th order, together with a material line on each particle (dm/dt = L m), whose length gives the stretch.
"""

import os

import numpy as np

from Source.Post_processing.Analysis import Locator

_TOLERANCE = 1e-9            # barycentric coordinate allowed below zero on the face of a simplex


# ----- locating many points at once ---------------------------------------------------------------------------------------

class PointLocator:

    """Simplex that holds each point, for many points at once: a k-d tree of the simplex centroids gives candidates, the previous
    simplex of a moving point is tried first. Also the gradient of the barycentric coordinates of every simplex (the gradient of
    a linear interpolation)."""

    def __init__(self, mesh):

        from scipy.spatial import cKDTree

        base = Locator(mesh)
        if base.dimension == 1:
            raise NotImplementedError("El análisis de mezcla necesita una malla 2D o 3D.")

        d = self.dimension = base.dimension
        valid = base._valid
        self.coords = base.coords
        self.simplices = base.simplices[valid]
        self._inverse = base._inverse[valid]                                         # (m, d, d): tail coordinates = inverse (x - origin)
        self._origin = base._origin[valid]
        self._low, self._high = base._low[valid], base._high[valid]
        self._slack = base._tolerance

        self.gradients = np.empty((len(self.simplices), d + 1, d))                   # grad of each barycentric coordinate
        self.gradients[:, 1:, :] = self._inverse
        self.gradients[:, 0, :] = -self._inverse.sum(axis=1)
        factorial = 2.0 if d == 2 else 6.0
        self.measures = 1.0 / (factorial * np.abs(np.linalg.det(self._inverse)))

        self._tree = cKDTree(self.coords[self.simplices].mean(axis=1))

    def _bary(self, cells, points):

        tail = np.einsum('...ab,...b->...a', self._inverse[cells], points - self._origin[cells])
        return np.concatenate([1.0 - tail.sum(axis=-1, keepdims=True), tail], axis=-1)

    def locate(self, points, guess=None):

        """(cells (n,), barycentric weights (n, d+1)) of points (n, d); cell -1 and NaN weights outside the mesh. guess: a cell per
        point (or -1) tried first."""

        points = np.atleast_2d(np.asarray(points, dtype=float))
        n, d = len(points), self.dimension
        cells = np.full(n, -1, dtype=int)
        bary = np.full((n, d + 1), np.nan)
        todo = np.arange(n)

        if guess is not None:
            guess = np.asarray(guess, dtype=int)
            has = todo[guess >= 0]
            if has.size:
                b = self._bary(guess[has], points[has])
                inside = b.min(axis=1) >= -_TOLERANCE
                cells[has[inside]], bary[has[inside]] = guess[has[inside]], b[inside]
            todo = np.flatnonzero(cells < 0)

        for k in (8, 32):
            if todo.size == 0:
                break
            k = min(k, len(self.simplices))
            _, near = self._tree.query(points[todo], k=k)
            near = np.asarray(near).reshape(len(todo), k)
            b = self._bary(near, points[todo][:, None, :])                         # (t, k, d+1)
            worst = b.min(axis=2)
            best = np.argmax(worst, axis=1)
            rows = np.arange(len(todo))
            found = worst[rows, best] >= -_TOLERANCE
            cells[todo[found]] = near[rows[found], best[found]]
            bary[todo[found]] = b[rows[found], best[found]]
            todo = todo[~found]

        for i in todo:                                                               # last resort: every simplex whose box holds the point
            near = np.flatnonzero(np.all((points[i] >= self._low - self._slack) & (points[i] <= self._high + self._slack), axis=1))
            if near.size == 0:
                continue
            b = self._bary(near, points[i][None, :])
            best = int(np.argmax(b.min(axis=1)))
            if b[best].min() >= -_TOLERANCE:
                cells[i], bary[i] = near[best], b[best]

        return cells, bary

    def interpolate(self, values, cells, bary):

        """Nodal values (n_nodes, ...) at located points."""

        return np.einsum('nk,nk...->n...', bary, values[self.simplices[cells]])

    def gradient(self, values, cells):

        """Gradient of a nodal vector field (n_nodes, d) at located points: L[n, a, b] = d u_a / d x_b."""

        return np.einsum('nka,nkb->nab', values[self.simplices[cells]], self.gradients[cells])


def _locator(mesh):

    cache = mesh.__dict__.setdefault('_mixing_cache', {})
    if 'locator' not in cache:
        cache['locator'] = PointLocator(mesh)
    return cache['locator']


# ----- the velocity in space and time -------------------------------------------------------------------------------------

class FlowHistory:

    """Velocity u(x, t) from nodal fields: one field (steady flow) or a series in time, repeated with a period if given.

    velocities: (n_nodes, d) or (k, n_nodes, d) (a flat (k, n_nodes * d) is accepted). times: (k,) increasing. period: the series
    repeats every period, starting at times[0]; the field at times[0] + period is the one at times[0] and is added if missing.
    bodies: moving parts (MovingBody) to tell which particles end up inside one; body_offset is added to the time of the particles
    to get the time of the parts (the flow.moving_time of a transient model)."""

    def __init__(self, mesh, velocities, times=None, period=None, bodies=(), body_offset=0.0):

        self.mesh = mesh
        self.locator = _locator(mesh)
        d = self.locator.dimension
        n_nodes = len(self.locator.coords)

        u = np.asarray(velocities, dtype=float)
        if times is None:
            if u.size != n_nodes * d:
                raise ValueError(f"Una sola velocidad debe tener {n_nodes} x {d} valores (recibidos {u.size}).")
            u = u.reshape(1, n_nodes, d)
            times = np.zeros(1)
        else:
            times = np.asarray(times, dtype=float).ravel()
            if u.size != len(times) * n_nodes * d:
                raise ValueError(f"Se esperaban {len(times)} velocidades de {n_nodes} x {d} valores (recibido un arreglo de forma {u.shape}).")
            u = u.reshape(len(times), n_nodes, d)
            if np.any(np.diff(times) <= 0):
                raise ValueError("Los tiempos de la serie deben ser crecientes.")

        if period is not None:
            period = float(period)
            if period <= 0 or times[-1] - times[0] > period * (1 + 1e-9):
                raise ValueError(f"El período ({period:g}) debe ser positivo y cubrir la serie ({times[0]:g} a {times[-1]:g}).")
            if times[-1] < times[0] + period * (1 - 1e-9):
                times = np.append(times, times[0] + period)
                u = np.concatenate([u, u[:1]])

        self.velocities, self.times, self.period = u, times, period
        self.bodies, self.body_offset = list(bodies), float(body_offset)

    @classmethod
    def from_sweep(cls, model, sweep, period=None):

        """From quasi_steady_sweep(model, times): the parts are at the time of the sweep. period: the motion repeats every period
        (half a turn for a two-flight screw, for example); without it the velocity stays at the first or last field outside the
        swept times."""

        from Source.Physics.MovingBody import _flow_of

        return cls(model.mesh, sweep['fields']['u'], sweep['times'], period, _flow_of(model).moving_bodies)

    @classmethod
    def from_model(cls, model, period=None):

        """From a solved model: its velocity (steady) or every step of a transient solution."""

        from Source.Post_processing.Result import Result

        result = Result(model)
        bodies, offset = (), 0.0
        try:
            from Source.Physics.MovingBody import _flow_of
            flow = _flow_of(model)
            bodies, offset = flow.moving_bodies, flow.moving_time
        except (ValueError, AttributeError):
            pass

        if result.n_steps > 1:
            u = np.array([result.field('u', k, component=None) for k in range(result.n_steps)])
            return cls(model.mesh, u, np.asarray(result.times, dtype=float), period, bodies, offset)

        return cls(model.mesh, result.field('u', component=None), None, None, bodies, offset)

    @property
    def dimension(self):
        return self.locator.dimension

    def _bracket(self, t):

        times = self.times
        if len(times) == 1:
            return 0, 0, 0.0
        if self.period is not None:
            t = times[0] + np.mod(t - times[0], self.period)
        k = int(np.clip(np.searchsorted(times, t, side='right') - 1, 0, len(times) - 2))
        s = float(np.clip((t - times[k]) / (times[k + 1] - times[k]), 0.0, 1.0))
        return k, k + 1, s

    def evaluate(self, points, t, guess=None):

        """(u (n, d), L (n, d, d), cells (n,)) at the points and time t; rows of points outside the mesh have cell -1 and NaN."""

        cells, bary = self.locator.locate(points, guess)
        n, d = len(cells), self.dimension
        u, L = np.full((n, d), np.nan), np.full((n, d, d), np.nan)
        ok = cells >= 0
        if ok.any():
            k0, k1, s = self._bracket(t)
            loc = self.locator
            u0, L0 = loc.interpolate(self.velocities[k0], cells[ok], bary[ok]), loc.gradient(self.velocities[k0], cells[ok])
            if s > 0.0:
                u1, L1 = loc.interpolate(self.velocities[k1], cells[ok], bary[ok]), loc.gradient(self.velocities[k1], cells[ok])
                u0, L0 = (1 - s) * u0 + s * u1, (1 - s) * L0 + s * L1
            u[ok], L[ok] = u0, L0
        return u, L, cells

    def velocity(self, points, t):

        """u (n, d) at the points and time t (NaN outside the mesh)."""

        return self.evaluate(np.atleast_2d(points), t)[0]

    def inside_bodies(self, points, t):

        """True for the points inside a moving part at time t."""

        points = np.atleast_2d(points)
        inside = np.zeros(len(points), dtype=bool)
        good = np.all(np.isfinite(points), axis=1)
        for body in self.bodies:
            inside[good] |= body.fraction(points[good], t + self.body_offset) > 0.5
        return inside

    def push_out(self, points, t):

        """Points inside a moving part at time t taken to just outside its surface, along the gradient of its level function (a
        thousandth of the size of the mesh away from it): a particle cannot enter a solid, but the penalized velocity, interpolated
        between the angles of a sweep, can carry it in. Returns (points, moved (n,) bool)."""

        points = np.array(points, dtype=float)
        moved = np.zeros(len(points), dtype=bool)
        if not self.bodies:
            return points, moved

        size = np.ptp(self.locator.coords, axis=0).max()
        offset, delta = 1e-3 * size, 1e-7 * size
        good = np.flatnonzero(np.all(np.isfinite(points), axis=1))
        for body in self.bodies:
            tb = t + self.body_offset
            ref = body.motion.to_reference(points[good], tb)
            inside = body.shape(ref) < 0.0
            if not inside.any():
                continue
            q = ref[inside]
            eye = np.eye(q.shape[1]) * delta
            for _ in range(6):                                       # Newton on phi(q) = offset
                phi = body.shape(q)
                grad = np.stack([(body.shape(q + e) - body.shape(q - e)) / (2 * delta) for e in eye], axis=-1)
                q = q - ((phi - offset) / np.maximum(np.sum(grad ** 2, axis=1), 1e-300))[:, None] * grad
            which = good[inside]
            points[which] = body.motion.from_reference(q, tb)
            moved[which] = True
        return points, moved


# ----- kinematic measures -------------------------------------------------------------------------------------------------

def _split(L):

    D = 0.5 * (L + np.swapaxes(L, -1, -2))
    W = 0.5 * (L - np.swapaxes(L, -1, -2))
    return D, W


def _measures(L, m):

    """Shear rate sqrt(2 D:D), flow type |D| / (|D| + |W|) and stretching efficiency (m.D.m) / |D| for unit vectors m."""

    D, W = _split(L)
    normD = np.sqrt(np.einsum('nab,nab->n', D, D))
    normW = np.sqrt(np.einsum('nab,nab->n', W, W))
    total = normD + normW
    flow_type = np.divide(normD, total, out=np.zeros_like(total), where=total > 0)
    efficiency = np.divide(np.einsum('na,nab,nb->n', m, D, m), normD, out=np.zeros_like(normD), where=normD > 0)
    return np.sqrt(2.0) * normD, flow_type, efficiency


def flow_type(mesh, velocity):

    """Flow-type parameter lambda = |D| / (|D| + |W|) at the nodes (Manas-Zloczower): 0 pure rotation, 0.5 simple shear, 1 pure
    elongation. velocity: nodal (n_nodes, d) or flat. It is the measure-weighted mean over the simplices around each node, NaN where
    the fluid is at rest."""

    L = velocity_gradient(mesh, velocity, per_simplex=True)
    loc = _locator(mesh)
    D, W = _split(L)
    normD = np.sqrt(np.einsum('nab,nab->n', D, D))
    normW = np.sqrt(np.einsum('nab,nab->n', W, W))
    value = np.divide(normD, normD + normW, out=np.full_like(normD, np.nan), where=(normD + normW) > 0)

    weight = np.where(np.isfinite(value), loc.measures, 0.0)
    total = np.zeros(len(loc.coords))
    count = np.zeros(len(loc.coords))
    for corner in range(loc.simplices.shape[1]):
        np.add.at(total, loc.simplices[:, corner], np.nan_to_num(value) * weight)
        np.add.at(count, loc.simplices[:, corner], weight)
    out = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
    out[~np.isin(np.arange(len(out)), loc.simplices)] = np.nan
    return out


def velocity_gradient(mesh, velocity, per_simplex=False):

    """Gradient L = du/dx of the linear interpolation of a nodal velocity: per simplex of the locator (m, d, d), or at the nodes
    (n_nodes, d, d) as the measure-weighted mean of the simplices around each node."""

    loc = _locator(mesh)
    d = loc.dimension
    u = np.asarray(velocity, dtype=float).reshape(len(loc.coords), d)
    L = loc.gradient(u, np.arange(len(loc.simplices)))
    if per_simplex:
        return L

    total = np.zeros((len(loc.coords), d, d))
    count = np.zeros(len(loc.coords))
    for corner in range(loc.simplices.shape[1]):
        np.add.at(total, loc.simplices[:, corner], L * loc.measures[:, None, None])
        np.add.at(count, loc.simplices[:, corner], loc.measures)
    return total / np.maximum(count, 1e-300)[:, None, None]


# ----- releasing particles ------------------------------------------------------------------------------------------------

def _model_mesh(source):

    return getattr(source, 'mesh', source)


def seed_points(source, n, t=0.0, region=None, seed=0, exclude_bodies=True):

    """n random points (n, d) spread evenly in the fluid: inside the mesh, outside the moving parts at time t (when source is a model
    or a FlowHistory with parts) and, if given, where region(x, y[, z]) is true."""

    mesh = _model_mesh(source)
    loc = _locator(mesh)
    d = loc.dimension
    bodies, offset = [], 0.0
    if isinstance(source, FlowHistory):
        bodies, offset = source.bodies, source.body_offset
    elif exclude_bodies and hasattr(source, 'physics'):
        try:
            from Source.Physics.MovingBody import _flow_of
            bodies = _flow_of(source).moving_bodies
        except (ValueError, AttributeError):
            pass
    if not exclude_bodies:
        bodies = []

    rng = np.random.default_rng(seed)
    low, high = loc.coords.min(axis=0), loc.coords.max(axis=0)
    found = []
    count, tries = 0, 0
    while count < n:
        tries += 1
        if tries > 200:
            raise ValueError("No se encuentran suficientes puntos en el fluido: revise la región o las piezas.")
        batch = low + (high - low) * rng.random((max(2 * (n - count), 64), d))
        keep = loc.locate(batch)[0] >= 0
        for body in bodies:
            keep &= body.fraction(batch, t + offset) <= 0.5
        if region is not None:
            keep &= np.asarray(region(*batch.T), dtype=bool)
        found.append(batch[keep])
        count += int(keep.sum())
    return np.concatenate(found)[:n]


def inlet_particles(model, boundary, n, step=None, seed=0):

    """n particles (n, d) on an inlet and their weights (n,), the flow rate each one carries (they add up to the flow rate through
    the inlet; 2 pi r included if the model is axisymmetric). The particles are spread evenly over the inlet (so the slow parts near
    a wall have particles too) and sit just inside the domain. boundary: as Analysis.flux (selector, group name or facets)."""

    from Source.Post_processing.Result import Result
    from Source.Post_processing.Analysis import _facets

    from Source.Pre_processing.Elements import ELEMENTS

    result = Result(model)
    facets = _facets(result, boundary)
    loc = _locator(result.mesh)
    facet = ELEMENTS[result.discretization.element.facet_element]
    xyz = loc.coords[facets.nodes]                                  # (nf, nodes of a facet, d)
    normals = facets.normals.mean(axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    detJw = facets.detJw
    if result.axisymmetric:                                         # size of each facet without the r of the axisymmetric measure
        detJw = detJw / np.maximum(facets.x[..., 0], 1e-300)
    measure = detJw.sum(axis=1)

    share = n * measure / measure.sum()                             # stratified: particles per facet in proportion to its size
    counts = np.floor(share).astype(int)
    rest = n - counts.sum()
    counts[np.argsort(share - counts)[::-1][:rest]] += 1

    rng = np.random.default_rng(seed)
    points, areas, normal_of = [], [], []
    for f in np.flatnonzero(counts):
        c = counts[f]
        if facet.name.startswith('line'):                           # random points of the reference facet
            xi = (-1.0 + 2.0 * (np.arange(c) + rng.random(c)) / c)[:, None]
        elif facet.name.startswith('tri'):
            xi = rng.random((c, 2))
            flip = xi.sum(axis=1) > 1
            xi[flip] = 1.0 - xi[flip]
        else:
            xi = -1.0 + 2.0 * rng.random((c, 2))
        N = facet.shape(xi)[0]
        p = N @ xyz[f]
        size = np.linalg.norm(xyz[f] - xyz[f].mean(axis=0), axis=1).max()
        points.append(p - 1e-6 * size * normals[f])
        areas.append(np.full(c, measure[f] / c))
        normal_of.append(np.repeat(normals[f][None, :], c, axis=0))
    points, areas, normal_of = np.concatenate(points), np.concatenate(areas), np.concatenate(normal_of)

    u = result.field('u', step, component=None)
    cells, bary = loc.locate(points)
    if np.any(cells < 0):
        raise ValueError("Algunos puntos de la entrada quedan fuera de la malla.")
    inflow = -np.sum(loc.interpolate(u, cells, bary) * normal_of, axis=1)
    weights = np.maximum(inflow, 0.0) * areas
    if result.axisymmetric:
        weights = weights * 2.0 * np.pi * points[:, 0]
    if weights.sum() <= 0:
        raise ValueError("No entra fluido por esa frontera (u.n >= 0 en toda ella).")
    return points, weights


# ----- integrating the paths ----------------------------------------------------------------------------------------------

class Tracks:

    """Paths of particles and what they went through.

    times (s,): saved times. positions (s, n, d): NaN after a particle leaves the mesh. log_stretch (s, n): ln of the length of a
    material line carried by each particle (unit at the start), strain (s, n): accumulated shear strain, the integral of the shear
    rate sqrt(2 D:D) along the path. flow_type (n,) and efficiency (n,): time means of lambda = |D| / (|D| + |W|) and of the stretching
    efficiency (m.D.m) / |D| of the line. exit_time (n,): time at which the particle left the mesh (NaN if it did not), exit_position
    (n, d). pushes (n,): times a particle was put back out of a moving part. weights (n,): what each particle carries (a flow rate
    for an inlet release, 1 otherwise)."""

    def __init__(self, **fields):
        self.__dict__.update(fields)

    @property
    def n(self):
        return self.positions.shape[1]

    @property
    def exited(self):
        return np.isfinite(self.exit_time)

    def inside_bodies(self, flow, step=-1):

        """Fraction of the particles still in the mesh that lie inside a moving part at a saved step (trapped by the penalization)."""

        x = self.positions[step]
        alive = np.all(np.isfinite(x), axis=1)
        if not alive.any():
            return 0.0
        return float(flow.inside_bodies(x[alive], self.times[step]).mean())

    def residence_time(self, bins=40):

        """Residence-time distribution of the particles that left: {'t': bin centres, 'E': density (1/time), 'F': cumulative
        fraction at the bin ends 't_edges', 't_sorted' and 'F_sorted': the cumulative fraction at every exit (without bins), 'mean',
        'variance', 'minimum', 'exited': fraction of the weight that left}. Each particle counts with its weight (its flow rate for an
        inlet release), so E is the distribution of the fluid leaving."""

        out = self.exited
        if not out.any():
            raise ValueError("Ninguna partícula salió de la malla: alargue t_end o revise la salida.")
        t = self.exit_time[out] - self.times[0]
        w = self.weights[out]
        total = self.weights.sum()
        edges = np.linspace(0.0, t.max() * (1 + 1e-9), bins + 1) if np.isscalar(bins) else np.asarray(bins, dtype=float)
        hist, _ = np.histogram(t, bins=edges, weights=w)
        E = hist / (w.sum() * np.diff(edges))
        F = np.concatenate([[0.0], np.cumsum(hist)]) / w.sum()
        mean = float(np.sum(w * t) / w.sum())
        order = np.argsort(t)
        return {'t': 0.5 * (edges[1:] + edges[:-1]), 'E': E, 't_edges': edges, 'F': F, 'mean': mean,
                't_sorted': t[order], 'F_sorted': np.cumsum(w[order]) / w.sum(),
                'variance': float(np.sum(w * (t - mean) ** 2) / w.sum()), 'minimum': float(t.min()),
                'exited': float(w.sum() / total)}

    def to_vtk(self, base, labels=None):

        """Writes the particles of each saved time to base_0000.vtu ... (points with the arrays id, log_stretch, strain and label)
        and the collection base.pvd for ParaView. Returns the .pvd path."""

        from Source.Post_processing.VTK import _array_xml, write_pvd

        base = str(base)
        os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
        entries = []
        for s, t in enumerate(self.times):
            x = self.positions[s]
            alive = np.flatnonzero(np.all(np.isfinite(x), axis=1))
            points = np.zeros((len(alive), 3))
            points[:, :x.shape[1]] = x[alive]
            path = f"{base}_{s:04d}.vtu"
            with open(path, 'w', encoding='utf-8') as f:
                f.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n'
                        f'<UnstructuredGrid>\n<Piece NumberOfPoints="{len(alive)}" NumberOfCells="{len(alive)}">\n<PointData>\n')
                f.write(_array_xml('id', alive, np.int64))
                f.write(_array_xml('log_stretch', self.log_stretch[s, alive], np.float64))
                f.write(_array_xml('strain', self.strain[s, alive], np.float64))
                if labels is not None:
                    f.write(_array_xml('label', np.asarray(labels, dtype=float)[alive], np.float64))
                f.write('</PointData>\n<Points>\n' + _array_xml('Points', points, np.float64, 3) + '</Points>\n<Cells>\n')
                f.write(_array_xml('connectivity', np.arange(len(alive)), np.int64))
                f.write(_array_xml('offsets', np.arange(1, len(alive) + 1), np.int64))
                f.write(_array_xml('types', np.ones(len(alive)), np.uint8))
                f.write('</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n')
            entries.append((float(t), path))
        return write_pvd(base + '.pvd', entries)


def _rk4(flow, x, m, cells, t, h):

    """One Runge-Kutta step of the path and of the unit line m. Returns (x, m normalized, increments {log, strain, flow_type,
    efficiency} integrated over the step, ok, cells)."""

    def stage(xs, ms, ts, guess):
        u, L, c = flow.evaluate(xs, ts, guess)
        return u, np.einsum('nab,nb->na', L, ms), L, c

    weights = (1.0, 2.0, 2.0, 1.0)
    steps = (0.0, 0.5, 0.5, 1.0)
    ku, km, measures = [], [], []
    ok = np.ones(len(x), dtype=bool)
    xs, ms, c = x, m, cells
    for i, (a, w) in enumerate(zip(steps, weights)):
        if i > 0:
            xs = x + a * h * ku[-1]
            ms = m + a * h * km[-1]
        u, dm, L, c = stage(np.nan_to_num(xs), ms, t + a * h, c)
        bad = c < 0
        ok &= ~bad & np.all(np.isfinite(xs), axis=1)
        u[bad], dm[bad], L[bad] = 0.0, 0.0, 0.0
        unit = ms / np.maximum(np.linalg.norm(ms, axis=1, keepdims=True), 1e-300)
        measures.append(_measures(L, unit))
        ku.append(u)
        km.append(dm)

    x_new = x + h / 6.0 * sum(w * k for w, k in zip(weights, ku))
    m_new = m + h / 6.0 * sum(w * k for w, k in zip(weights, km))
    length = np.linalg.norm(m_new, axis=1)
    increments = {'log': np.log(np.maximum(length, 1e-300))}
    for j, name in enumerate(('strain', 'flow_type', 'efficiency')):
        increments[name] = h / 6.0 * sum(w * mm[j] for w, mm in zip(weights, measures))

    end_cells, _ = flow.locator.locate(x_new, c)
    ok &= end_cells >= 0
    return x_new, m_new / np.maximum(length, 1e-300)[:, None], increments, ok, end_cells


def _advance(flow, x, m, cells, t, h, level, max_level):

    """Step of size h with halving where it fails: (x, m, increments, exit times (NaN where it stayed), cells). A particle whose
    step still fails after max_level halvings leaves the mesh in the middle of its last substep, with its state there."""

    x1, m1, inc, ok, c1 = _rk4(flow, x, m, cells, t, h)
    exit_time = np.full(len(x), np.nan)
    if ok.all():
        return x1, m1, inc, exit_time, c1

    bad = np.flatnonzero(~ok)
    if level >= max_level:
        x1[bad], m1[bad], c1[bad] = x[bad], m[bad], -1
        for key in inc:
            inc[key][bad] = 0.0
        exit_time[bad] = t + 0.5 * h
        return x1, m1, inc, exit_time, c1

    xa, ma, inca, ea, ca = _advance(flow, x[bad], m[bad], cells[bad], t, 0.5 * h, level + 1, max_level)
    going = np.isnan(ea)
    xb, mb, incb, eb, cb = xa.copy(), ma.copy(), {k: np.zeros(len(bad)) for k in inca}, ea.copy(), ca.copy()
    if going.any():
        g = np.flatnonzero(going)
        xg, mg, incg, eg, cg = _advance(flow, xa[g], ma[g], ca[g], t + 0.5 * h, 0.5 * h, level + 1, max_level)
        xb[g], mb[g], eb[g], cb[g] = xg, mg, eg, cg
        for k in incb:
            incb[k][g] = incg[k]
    x1[bad], m1[bad], c1[bad], exit_time[bad] = xb, mb, cb, eb
    for k in inc:
        inc[k][bad] = inca[k] + incb[k]
    return x1, m1, inc, exit_time, c1


def track(flow, points, t_end, dt, t_start=0.0, save_every=1, directions=None, weights=None, seed=0, max_halvings=4,
          push_out=True, on_save=None):

    """Carries particles from t_start to t_end with steps dt (4th-order Runge-Kutta; a step that leaves the mesh is halved up to
    max_halvings times before the particle is taken as gone). flow: a FlowHistory. points (n, d): the starting positions.
    directions (n, d): the material lines carried by the particles (random unit vectors by default). weights (n,): what each one
    carries (ones by default; the flow rates of inlet_particles for a residence-time distribution). push_out: a particle that ends a
    step inside a moving part is put back on its surface (FlowHistory.push_out; Tracks.pushes counts how often). save_every: steps
    between saved states. on_save(k, t, tracks_so_far) after each save (a True return stops). Returns Tracks."""

    x = np.array(points, dtype=float).reshape(-1, flow.dimension)
    n, d = x.shape
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(n, d)) if directions is None else np.array(directions, dtype=float).reshape(n, d)
    m /= np.linalg.norm(m, axis=1, keepdims=True)

    _, _, cells = flow.evaluate(x, t_start)
    exit_time = np.where(cells >= 0, np.nan, t_start)
    exit_position = np.where((cells >= 0)[:, None], np.nan, x)
    log_stretch, strain = np.zeros(n), np.zeros(n)
    flow_type_sum, efficiency_sum, alive_time = np.zeros(n), np.zeros(n), np.zeros(n)
    pushes = np.zeros(n, dtype=int)

    n_steps = max(1, int(np.ceil((t_end - t_start) / dt - 1e-9)))
    h = (t_end - t_start) / n_steps
    saved = {'times': [], 'positions': [], 'log_stretch': [], 'strain': []}

    def save(t):
        alive = np.isnan(exit_time)
        saved['times'].append(t)
        saved['positions'].append(np.where(alive[:, None], x, np.nan))
        saved['log_stretch'].append(log_stretch.copy())
        saved['strain'].append(strain.copy())

    def result():
        mean = lambda total: np.divide(total, alive_time, out=np.full(n, np.nan), where=alive_time > 0)
        return Tracks(times=np.array(saved['times']), positions=np.array(saved['positions']),
                      log_stretch=np.array(saved['log_stretch']), strain=np.array(saved['strain']),
                      flow_type=mean(flow_type_sum), efficiency=mean(efficiency_sum), exit_time=exit_time.copy(),
                      exit_position=exit_position.copy(), pushes=pushes.copy(),
                      weights=np.ones(n) if weights is None else np.asarray(weights, dtype=float))

    save(t_start)
    for k in range(n_steps):
        t = t_start + k * h
        alive = np.flatnonzero(np.isnan(exit_time))
        if alive.size == 0:
            break
        xa, ma, inc, ea, ca = _advance(flow, x[alive], m[alive], cells[alive], t, h, 0, max_halvings)
        x[alive], m[alive], cells[alive] = xa, ma, ca
        log_stretch[alive] += inc['log']
        strain[alive] += inc['strain']
        flow_type_sum[alive] += inc['flow_type']
        efficiency_sum[alive] += inc['efficiency']
        gone = ~np.isnan(ea)
        alive_time[alive] += np.where(gone, ea - t, h)
        exit_time[alive[gone]] = ea[gone]
        exit_position[alive[gone]] = xa[gone]
        if push_out and flow.bodies:
            going = alive[~gone]
            xp, moved = flow.push_out(x[going], t + h)
            if moved.any():
                c, _ = flow.locator.locate(xp[moved], cells[going[moved]])
                back = c >= 0                                        # a point pushed out of the mesh stays where it was
                which = going[moved][back]
                x[which], cells[which] = xp[moved][back], c[back]
                pushes[which] += 1
        if (k + 1) % save_every == 0 or k == n_steps - 1:
            save(t + h)
            if on_save is not None and on_save(len(saved['times']) - 1, t + h, result()):
                break

    return result()


# ----- distributive mixing ------------------------------------------------------------------------------------------------

def segregation(points, labels, cells=20, bounds=None):

    """How mixed groups of particles are, counted in a grid of cells over the region of the particles (or bounds = (low, high)).

    labels (n,): the group of each particle (two or more). Returns
      'entropy_index': Shannon entropy of the groups in the cells over its value when every cell has the overall proportions
                       (0 segregated, 1 perfectly mixed; any number of groups);
      'intensity':     Danckwerts' intensity of segregation of the first group, variance of its fraction among cells over
                       c (1 - c) (1 segregated, 0 uniform; random particles give about 1 / particles per cell);
      'scale':         Danckwerts' scale of segregation, the integral of the correlation of the fraction of the first group
                       between cells up to its first zero (a length: the size of the unmixed clumps);
      'fraction':      the grid of the fraction of the first group (NaN in empty cells), 'edges' its cell edges per axis.
    Particles with NaN coordinates (gone) are left out."""

    points = np.asarray(points, dtype=float)
    labels = np.asarray(labels)
    keep = np.all(np.isfinite(points), axis=1)
    points, labels = points[keep], labels[keep]
    d = points.shape[1]
    groups, index = np.unique(labels, return_inverse=True)
    if len(groups) < 2:
        raise ValueError("Hacen falta al menos dos grupos de partículas.")

    low, high = (points.min(axis=0), points.max(axis=0)) if bounds is None else map(np.asarray, bounds)
    shape = tuple(np.broadcast_to(np.asarray(cells, dtype=int), (d,)))
    edges = [np.linspace(low[a], high[a], shape[a] + 1) for a in range(d)]
    ijk = [np.clip(np.searchsorted(edges[a], points[:, a], side='right') - 1, 0, shape[a] - 1) for a in range(d)]
    cell = np.ravel_multi_index(ijk, shape)
    counts = np.zeros((int(np.prod(shape)), len(groups)))
    np.add.at(counts, (cell, index), 1.0)

    N = counts.sum(axis=1)
    full = N > 0
    total = counts.sum(axis=0)
    P = total / total.sum()

    p = counts[full] / N[full, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        H = -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    S = np.sum(N[full] * H) / N.sum()
    S_max = -np.sum(P[P > 0] * np.log(P[P > 0]))

    c = p[:, 0]
    cbar = P[0]
    variance = np.sum(N[full] * (c - cbar) ** 2) / N.sum()
    intensity = variance / (cbar * (1 - cbar))

    centres = np.stack(np.meshgrid(*[0.5 * (e[1:] + e[:-1]) for e in edges], indexing='ij'), axis=-1).reshape(-1, d)[full]
    scale = _scale_of_segregation(centres, c - c.mean(), min(np.diff(e)[0] for e in edges))

    fraction = np.full(len(N), np.nan)
    fraction[full] = c
    return {'entropy_index': float(S / S_max), 'intensity': float(intensity), 'scale': scale,
            'fraction': fraction.reshape(shape), 'edges': edges}


def _scale_of_segregation(centres, deviation, spacing):

    from scipy.spatial.distance import pdist

    variance = np.mean(deviation ** 2)
    if variance <= 0 or len(centres) < 3:
        return 0.0
    if len(centres) > 4000:
        pick = np.random.default_rng(0).choice(len(centres), 4000, replace=False)
        centres, deviation = centres[pick], deviation[pick]
    r = pdist(centres)
    i, j = np.triu_indices(len(centres), 1)                         # the order of pdist
    product = deviation[i] * deviation[j]
    bins = np.arange(0.5, r.max() / spacing + 1.5) * spacing
    which = np.digitize(r, bins)
    sums = np.bincount(which, weights=product, minlength=len(bins) + 1)[:len(bins)]
    numbers = np.bincount(which, minlength=len(bins) + 1)[:len(bins)]
    R = np.concatenate([[1.0], np.divide(sums[1:], numbers[1:] * variance, out=np.zeros(len(bins) - 1), where=numbers[1:] > 0)])
    distance = np.concatenate([[0.0], 0.5 * (bins[1:] + bins[:-1])])
    negative = np.flatnonzero(R <= 0)
    if negative.size:
        j = negative[0]
        zero = distance[j - 1] + (distance[j] - distance[j - 1]) * R[j - 1] / (R[j - 1] - R[j])
        distance, R = np.append(distance[:j], zero), np.append(R[:j], 0.0)
    return float(np.trapezoid(R, distance) if hasattr(np, 'trapezoid') else np.trapz(R, distance))
