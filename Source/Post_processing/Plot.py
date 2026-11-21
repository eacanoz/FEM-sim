"""One call to draw a field of a solved model, whatever its dimension.

    from Source.Post_processing.Plot import plot, Post

    plot(model, 'T')                          # 1D: curve; 2D: filled contour; 3D: pyvista (or a message if it is missing)
    plot(model, 'u', step=10)                 # a step of a transient solution (default the last); a vector is drawn by its magnitude
    plot(model, 'T', step=[0, 5, -1])         # 1D: several steps on the same axes
    plot(model, 'u', component=0)             # one component of a vector field
    plot(model, 'T', ax=ax, vmin=0, vmax=200) # on an existing axes, with a fixed color range
    model.post.plot('T')                      # the same, from the model

It returns the matplotlib Figure (1D and 2D) or the pyvista plotter (3D) and shows the window only when the matplotlib backend is
interactive, so it is safe in scripts without a screen (MPLBACKEND=Agg) and in notebooks. save='T.png' writes the figure.
"""

import numpy as np

from Source.Post_processing import Analysis, Fields
from Source.Post_processing.Result import Result


def _pyplot():

    import matplotlib.pyplot as plt

    return plt


def _label(name, component):
    return Fields.label(name, component)


def _finish(figure, show, save):

    if save is not None:
        figure.savefig(save, dpi=150, bbox_inches='tight')

    if show is None:
        show = bool(getattr(figure.canvas, 'required_interactive_framework', None))
    if show:
        _pyplot().show()


def _plot_1d(result, name, steps, component, ax, title):

    plt = _pyplot()
    figure, ax = (ax.figure, ax) if ax is not None else plt.subplots()

    x = result.mesh.coords[:, 0]
    order = np.argsort(x)
    for step in steps:
        label = None if result.times is None else f"t = {result.time_of(step):.4g}"
        ax.plot(x[order], result.field(name, step, component)[order], marker='o', markersize=3, label=label)

    ax.set_xlabel("x [m]")
    ax.set_ylabel(_label(name, component))
    ax.grid(alpha=0.3)
    if len(steps) > 1:
        ax.legend()
    if title:
        ax.set_title(title)

    return figure


def _plot_2d(result, name, step, component, ax, levels, vmin, vmax, cmap, title, show_mesh, hide=None):

    """Filled contour on an axes. hide: boolean per node, the triangles with a hidden node are left out (nodes with no value, NaN,
    are always hidden: the nodes a filling has not reached)."""

    plt = _pyplot()
    figure, ax = (ax.figure, ax) if ax is not None else plt.subplots()

    values = result.field(name, step, component)
    triangulation = result.mesh.triangulation()

    hidden = ~np.isfinite(values)
    if hide is not None:
        hidden = hidden | np.asarray(hide, dtype=bool)
    if hidden.any():
        triangulation.set_mask(hidden[triangulation.triangles].any(axis=1))
        values = np.where(hidden, 0.0, values)
    shown = values[~hidden] if hidden.any() else values

    cmap = cmap or Fields.colormap(name)
    if vmin is None and vmax is None and Fields.is_symmetric(name) and shown.size:
        vmax = float(np.abs(shown).max())
        vmin = -vmax
    if vmin is None:
        vmin = float(shown.min()) if shown.size else 0.0
    if vmax is None:
        vmax = float(shown.max()) if shown.size else 1.0

    flat = (vmax - vmin) <= 1e-12 * max(abs(vmin), abs(vmax), 1e-300)       # a uniform field: tricontourf needs a range
    if flat:
        vmin, vmax = vmin - 0.5, vmax + 0.5

    if shown.size and not np.all(triangulation.mask if triangulation.mask is not None else False):
        edges = np.linspace(vmin, vmax, int(levels) + 1) if np.isscalar(levels) else np.asarray(levels, dtype=float)
        contour = ax.tricontourf(triangulation, values, levels=edges, vmin=vmin, vmax=vmax, cmap=cmap, extend='both')
        figure.colorbar(contour, ax=ax, label=_label(name, component))
        if show_mesh:
            ax.triplot(triangulation, color='k', linewidth=0.3, alpha=0.5)
    else:                                                                   # nothing to draw yet: the frame of the part
        coords = result.mesh.coords
        ax.set_xlim(coords[:, 0].min(), coords[:, 0].max())
        ax.set_ylim(coords[:, 1].min(), coords[:, 1].max())

    ax.set_aspect('equal')
    ax.set_xlabel("r [m]" if result.axisymmetric else "x [m]")
    ax.set_ylabel("z [m]" if result.axisymmetric else "y [m]")

    time = result.time_of(step)
    ax.set_title(title or (name if time is None else f"{name}, t = {time:.4g}"))

    return figure


def plot(source, field=None, step=None, component='magnitude', ax=None, levels=24, vmin=None, vmax=None, cmap=None,
         title=None, show_mesh=False, show=None, save=None, **view_options):

    """Draws a nodal field of a solved Model (or a HeleShawFilling). field: name (default the first field). step: index of a time step
    (default the last; in 1D a list overlays several). component: 'magnitude' (default for vectors), an integer, or None. levels,
    vmin, vmax, cmap, show_mesh: 2D contour options. ax: existing axes (1D and 2D). show: True/False forces the window; None
    shows it only with an interactive backend. save: path of an image. In 3D (and surfaces) view_options go to Viewer.show
    (warp, cut, show_edges, ...) and the pyvista plotter is returned, otherwise the Figure."""

    result = Result(source)
    if not result.fields:
        raise RuntimeError("No hay campos nodales que dibujar.")

    name = field or result.fields[0]
    if not result.has(name):
        raise KeyError(f"Campo {name!r} desconocido (disponibles: {result.available_fields}).")

    if component not in (None, 'magnitude') and not result.is_vector(name):
        raise ValueError(f"El campo {name!r} es escalar: component no aplica.")

    if result.dimension == 1:
        steps = list(step) if isinstance(step, (list, tuple, np.ndarray)) else [step]
        figure = _plot_1d(result, name, steps, component, ax, title)
    elif result.dimension == 2 or result.is_planar:
        if isinstance(step, (list, tuple, np.ndarray)):
            raise ValueError("En 2D se dibuja un paso por llamada (use animate para una secuencia).")
        figure = _plot_2d(result, name, step, component, ax, levels, vmin, vmax, cmap, title, show_mesh)
    else:
        return _plot_3d(result, name, step, save, show, view_options, cmap, title, component)

    _finish(figure, show, save)

    return figure


def _plot_3d(result, name, step, save, show, view_options, cmap, title, component):

    from Source.Post_processing import Viewer

    if component not in (None, 'magnitude'):
        raise NotImplementedError("En 3D se dibuja el campo escalar o la magnitud del vector; use un campo escalar derivado.")
    if not Viewer.available():
        raise ImportError("Las mallas 3D necesitan pyvista. " + Viewer.INSTALL_HINT)

    off_screen = (not show) if show is not None else None
    return Viewer.show(result, name, step=step, screenshot=save, off_screen=off_screen, cmap=cmap or Fields.colormap(name),
                       title=title or Fields.label(name), **view_options)


def plot_line(source, field, p0, p1, n=101, step=None, component='magnitude', ax=None, show=None, save=None, title=None):

    """Profile of a field along the segment p0-p1 (one curve per step if step is a list). Returns the Figure."""

    from Source.Post_processing import Analysis

    result = Result(source)
    plt = _pyplot()
    figure, ax = (ax.figure, ax) if ax is not None else plt.subplots()

    steps = list(step) if isinstance(step, (list, tuple, np.ndarray)) else [step]
    for one in steps:
        s, values = Analysis.line(result, field, p0, p1, n, one, component)
        time = result.time_of(one)
        ax.plot(s, values, label=None if time is None else f"t = {time:.4g}")

    ax.set_xlabel("distancia [m]")
    ax.set_ylabel(_label(field, component))
    ax.grid(alpha=0.3)
    if len(steps) > 1:
        ax.legend()
    if title:
        ax.set_title(title)

    _finish(figure, show, save)

    return figure


def plot_history(source, field, points, component='magnitude', ax=None, show=None, save=None, title=None):

    """Evolution in time of a field at one point or at several (a list of coordinates, one curve each). Returns the Figure."""

    from Source.Post_processing import Analysis

    result = Result(source)
    plt = _pyplot()
    figure, ax = (ax.figure, ax) if ax is not None else plt.subplots()

    points = np.atleast_2d(points)
    for point in points:
        t, values = Analysis.history(result, field, point, component)
        ax.plot(t, values, marker='o' if len(t) == 1 else None, label=str(tuple(float(c) for c in point)))

    ax.set_xlabel("tiempo [s]")
    ax.set_ylabel(_label(field, component))
    ax.grid(alpha=0.3)
    if len(points) > 1:
        ax.legend()
    if title:
        ax.set_title(title)

    _finish(figure, show, save)

    return figure


class Post:

    """What `model.post` gives: the post-processing of a solved model with the model already bound."""

    def __init__(self, source):
        self._source = source
        self._result = None

    @property
    def result(self):

        source = self._source
        if self._result is None:
            self._result = Result(source)                      # raises if the model has no solution yet
        elif not hasattr(source, 'sol'):                       # a filling or injection case: its arrays are read again after a new run
            self._result = Result._renewed(self._result)
        elif source.sol is not self._result._arrays:           # a model solved again
            self._result = Result(source)

        return self._result

    @property
    def fields(self):
        return self.result.fields

    def plot(self, field=None, **options):
        return plot(self.result, field, **options)

    def plot_line(self, field, p0, p1, **options):
        return plot_line(self.result, field, p0, p1, **options)

    def plot_history(self, field, points, **options):
        return plot_history(self.result, field, points, **options)

    def report(self, path=None, title=None, subtitle=None, **options):

        """Writes the HTML report of the model (a flow, a transient solution, a filling: the sections it needs) and returns its path.
        Default path: <name>_report.html. options go to Report.add_model (fields, max_fields, step)."""

        from Source.Post_processing.Report import Report

        source = self._source
        name = getattr(source, 'name', None) or 'informe'
        report = Report(title or name, subtitle)

        if self.result._filling:
            report.add_injection(self.result)
        else:
            report.add_model(source, **options)

        return report.save(path or f"{name}_report.html")

    def flow(self, **options):

        from Source.Post_processing.Presets import flow

        return flow(self.result, **options)

    def streamlines(self, **options):

        from Source.Post_processing.Presets import streamlines

        return streamlines(self.result, **options)

    def injection(self, **options):

        from Source.Post_processing.Presets import injection

        return injection(self.result, **options)

    def animate_filling(self, path, **options):

        from Source.Post_processing.Animation import animate_filling

        return animate_filling(self.result, path, **options)

    def animate(self, field, path, **options):

        from Source.Post_processing.Animation import animate

        return animate(self.result, field, path, **options)

    def sample(self, field, points, **options):
        return Analysis.sample(self.result, field, points, **options)

    def line(self, field, p0, p1, n=101, **options):
        return Analysis.line(self.result, field, p0, p1, n, **options)

    def history(self, field, point, **options):
        return Analysis.history(self.result, field, point, **options)

    def measure(self, region=None):
        return Analysis.measure(self.result, region)

    def integrate(self, field, region=None, **options):
        return Analysis.integrate(self.result, field, region, **options)

    def average(self, field, region=None, **options):
        return Analysis.average(self.result, field, region, **options)

    def boundary_integral(self, field, boundary=None, **options):
        return Analysis.boundary_integral(self.result, field, boundary, **options)

    def flux(self, field, boundary=None, **options):
        return Analysis.flux(self.result, field, boundary, **options)

    def summary(self, step=None, print_table=True):

        """Min, max and mean of every field at one step (default the last), as a list of rows; also printed unless print_table=False."""

        result = self.result
        rows = result.statistics(step)

        if print_table:
            when = '' if result.times is None else f", t = {result.time_of(step):.4g}"
            print(f"Campos{when}")
            width = max(len(r['campo']) for r in rows)
            for r in rows:
                print(f"  {r['campo']:<{width}}  min {r['min']:>12.5g}  max {r['max']:>12.5g}  media {r['media']:>12.5g}")

        return rows
