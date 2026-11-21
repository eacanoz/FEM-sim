"""Uniform view of what a simulation leaves behind, so the plotting and reporting code does not repeat itself.

    result = Result(model)            # a solved Model, or a HeleShawFilling
    result.fields                     # names of the nodal fields
    result.n_steps, result.times      # 1 and None in a steady solution
    result.field('u', step=-1)        # (nodes,) array; a vector field gives its magnitude (component=None keeps the vector)
    result.field('u', component=0)    # one component
    result.value_range('T')           # (min, max) over every step: a fixed color scale for an animation
    result.series('T')                # (nodes, n_steps)
    result.has('vorticity')           # True if it is stored or can be derived (vorticity, divergence, shear_rate from the velocity 'u')
    result.dimension                  # 1, 2 or 3: number of coordinates of the nodes

Everything is read-only and no copy of the solution is made.
"""

import numpy as np


_DERIVED = ('vorticity', 'divergence', 'shear_rate')


class Result:

    def __new__(cls, source):

        return source if isinstance(source, Result) else super().__new__(cls)           # a Result is not wrapped again: it keeps its caches

    def __init__(self, source):

        if isinstance(source, Result):
            return

        self.case = source                                                                  # what the user gave (an InjectionCase, maybe)
        if hasattr(source, 'filling') and hasattr(source, 'clamp_history'):                # InjectionCase: its HeleShawFilling
            source = source.filling

        self.source = source
        self._cache = {}
        self._filling = False

        if hasattr(source, 'sol') and hasattr(source, 'mesh'):
            if source.sol is None:
                raise RuntimeError("El modelo no tiene solucion: llame a solve() antes del posprocesado.")
            self._arrays = source.sol
        elif hasattr(source, 'fill_time') and hasattr(source, 'mesh'):                      # HeleShawFilling
            self._filling = True
            self._arrays = {name: getattr(source, name, None) for name in ('fill_time', 'p', 'fill_factor')}
            if getattr(source, 'thermal', None) is not None:                                # with the energy equation across the gap
                self._arrays['T'] = source.mean_temperature()
                self._arrays['frozen_fraction'] = source.frozen_fraction()
            if getattr(source, 'crystal', None) is not None:
                self._arrays['crystallinity'] = source.crystallinity() @ source.thermal['dz']
        else:
            raise TypeError("Result: se esperaba un Model resuelto o un HeleShawFilling.")

    @classmethod
    def _renewed(cls, old):

        """A new Result of the same source (its arrays are read again) that keeps the geometry caches of the old one."""

        new = cls(old.case)
        new._cache = old._cache
        return new

    # --- geometry ---------------------------------------------------------------------------------------------------

    @property
    def mesh(self):
        return self.source.mesh

    @property
    def dimension(self):
        return int(self.mesh.coords.shape[1])

    @property
    def axisymmetric(self):
        return bool(getattr(self.source, 'axisymmetric', False))

    @property
    def is_planar(self):

        """True if every node lies in one z = 0 plane (a 2D mesh, or a flat surface given with three coordinates)."""

        coords = self.mesh.coords
        return coords.shape[1] < 3 or bool(np.ptp(coords[:, 2]) <= 1e-12 * max(np.ptp(coords, axis=0).max(), 1e-300))

    # --- fields and time ----------------------------------------------------------------------------------------------

    @property
    def n_nodes(self):
        return len(self.mesh.coords)

    @property
    def fields(self):

        names = []
        for name, values in self._arrays.items():
            if values is None:
                continue
            shape = np.shape(values)
            if shape and shape[0] == self.n_nodes:
                names.append(name)

        return names

    @property
    def available_fields(self):

        """Stored fields plus the ones derived from the velocity: vorticity, divergence and (if absent) shear_rate."""

        names = self.fields
        if self._has_velocity():
            names = names + [n for n in _DERIVED if n not in names]

        return names

    def has(self, name):
        return name in self.available_fields

    def _has_velocity(self):

        if 'u' not in self.fields or self._filling:
            return False
        shape = np.shape(self._arrays['u'])

        return len(shape) >= 2 and shape[1] == self.dimension >= 2

    @property
    def _times(self):

        """Times of the stored steps, read from the model each time (a new solve may have changed them); None if steady or a filling."""

        vector = None if self._filling else self.source.timeVector
        return None if vector is None else np.asarray(vector, dtype=float)

    @property
    def times(self):
        return self._times

    @property
    def n_steps(self):
        return 1 if self._times is None else len(self._times)

    def _is_series(self, values):
        return self._times is not None and values.shape[-1] == len(self._times) and values.ndim >= 2

    def step_index(self, step=None):

        """Index of a step (None: the last one; negative values count from the end); always 0 in a steady solution."""

        if self._times is None:
            return 0

        n = len(self._times)
        index = n - 1 if step is None else int(step)
        if not -n <= index < n:
            raise IndexError(f"Paso {step} fuera de rango (hay {n}).")

        return index % n

    def time_of(self, step=None):
        return None if self._times is None else float(self._times[self.step_index(step)])

    def raw(self, name, step=None):

        """Nodal array of a field at one step with the shape the solver gave it: (nodes,) or (nodes, components)."""

        if name not in self.fields:
            if name in _DERIVED and self._has_velocity():
                return self._derive(name, step)
            raise KeyError(f"Campo {name!r} desconocido (disponibles: {self.available_fields}).")

        values = np.asarray(self._arrays[name], dtype=float)
        if self._is_series(values):
            values = values[..., self.step_index(step)]

        return values

    def field(self, name, step=None, component='magnitude'):

        """(nodes,) array of a field. A scalar is returned as it is; a vector gives its magnitude (default), one component
        (an integer) or, with component=None, the whole (nodes, k) array."""

        values = self.raw(name, step)

        if values.ndim == 1 or component is None:
            return values

        if component == 'magnitude':
            return np.linalg.norm(values, axis=1)

        return values[:, int(component)]

    def series(self, name, component='magnitude'):

        """(nodes, n_steps) array of a field over every step (a single column in a steady solution)."""

        return np.stack([self.field(name, i, component) for i in range(self.n_steps)], axis=1)

    @property
    def discretization(self):

        """Discretization of the mesh (quadrature data for integrals and boundary facets), built on first use and kept."""

        from Source.Simulation.Discretization import Discretization

        return self.cached('discretization', lambda: Discretization(self.mesh, axisymmetric=self.axisymmetric))

    def cached(self, name, build):

        """Something that depends only on the mesh (quadrature data, point locator), built once and rebuilt if the mesh changes."""

        key = id(self.mesh.coords)
        entry = self._cache.get(name)
        if entry is None or entry[0] != key:
            entry = self._cache[name] = (key, build())

        return entry[1]

    def _derive(self, name, step):

        """Nodal field derived from the velocity: gradients at the Gauss points, projected to the nodes (Discretization.project)."""

        disc = self.discretization
        velocity = self.raw('u', step)
        gradient = disc.gradient(velocity)                                      # (nel, ngp, k, dim): G[..., a, b] = d u_a / d x_b
        radial = disc.interpolate(velocity)[..., 0] / disc.radius if self.axisymmetric else None

        if name == 'divergence':
            values = np.trace(gradient, axis1=-2, axis2=-1)
            if radial is not None:
                values = values + radial
        elif name == 'shear_rate':
            strain = 0.5 * (gradient + np.swapaxes(gradient, -1, -2))
            square = 2.0 * np.einsum('egab,egab->eg', strain, strain)
            if radial is not None:
                square = square + 2.0 * radial ** 2
            values = np.sqrt(square)
        elif disc.dim == 2:                                                     # vorticity d v/d x - d u/d y (r-z: d u_z/d r - d u_r/d z)
            values = gradient[..., 1, 0] - gradient[..., 0, 1]
        else:
            values = np.stack([gradient[..., 2, 1] - gradient[..., 1, 2], gradient[..., 0, 2] - gradient[..., 2, 0],
                               gradient[..., 1, 0] - gradient[..., 0, 1]], axis=-1)

        return disc.project(values)

    def is_vector(self, name):
        return self.raw(name, 0).ndim == 2

    def value_range(self, name, component='magnitude', steps=None):

        """(min, max) of a field over the given steps (default every step): the same color scale for all the frames of an animation."""

        indices = range(self.n_steps) if steps is None else [self.step_index(s) for s in steps]
        low, high = np.inf, -np.inf
        for index in indices:
            values = self.field(name, index, component)
            low, high = min(low, float(np.nanmin(values))), max(high, float(np.nanmax(values)))

        return low, high

    def statistics(self, step=None, fields=None):

        """Rows {'campo', 'min', 'max', 'media'} of the fields at one step (the magnitude for vectors)."""

        return [{'campo': name, 'min': float(np.nanmin(v)), 'max': float(np.nanmax(v)), 'media': float(np.nanmean(v))}
                for name in (fields or self.fields) for v in [self.field(name, step)]]
