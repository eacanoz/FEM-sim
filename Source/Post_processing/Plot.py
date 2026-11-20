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

from Source.Post_processing.Result import Result

_LABELS = {'T': 'T [°C]', 'p': 'p [Pa]', 'fill_time': 'tiempo de llenado [s]', 'fill_factor': 'fill factor'}


def _pyplot():

    import matplotlib.pyplot as plt

    return plt


def _label(name, component):

    base = _LABELS.get(name, name)
    if component is None or component == 'magnitude':
        return base
    return f"{base} (comp. {component})"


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


def _plot_2d(result, name, step, component, ax, levels, vmin, vmax, cmap, title, show_mesh):

    plt = _pyplot()
    figure, ax = (ax.figure, ax) if ax is not None else plt.subplots()

    values = result.field(name, step, component)
    triangulation = result.mesh.triangulation()

    if vmin is None:
        vmin = float(values.min())
    if vmax is None:
        vmax = float(values.max())

    flat = (vmax - vmin) <= 1e-12 * max(abs(vmin), abs(vmax), 1e-300)       # a uniform field: tricontourf needs a range
    if flat:
        vmin, vmax = vmin - 0.5, vmax + 0.5
    edges = np.linspace(vmin, vmax, int(levels) + 1) if np.isscalar(levels) else np.asarray(levels, dtype=float)
    contour = ax.tricontourf(triangulation, values, levels=edges, vmin=vmin, vmax=vmax, cmap=cmap, extend='both')
    figure.colorbar(contour, ax=ax, label=_label(name, component))

    if show_mesh:
        ax.triplot(triangulation, color='k', linewidth=0.3, alpha=0.5)

    ax.set_aspect('equal')
    ax.set_xlabel("r [m]" if result.axisymmetric else "x [m]")
    ax.set_ylabel("z [m]" if result.axisymmetric else "y [m]")

    time = result.time_of(step)
    ax.set_title(title or (name if time is None else f"{name}, t = {time:.4g}"))

    return figure


def plot(source, field=None, step=None, component='magnitude', ax=None, levels=24, vmin=None, vmax=None, cmap='viridis',
         title=None, show_mesh=False, show=None, save=None, **view_options):

    """Draws a nodal field of a solved Model (or a HeleShawFilling). field: name (default the first field). step: index of a time step
    (default the last; in 1D a list overlays several). component: 'magnitude' (default for vectors), an integer, or None. levels,
    vmin, vmax, cmap, show_mesh: 2D contour options. ax: existing axes (1D and 2D). show: True/False forces the window; None
    shows it only with an interactive backend. save: path of an image. In 3D (and surfaces) view_options go to Viewer.show
    (warp, cut, show_edges, ...) and the pyvista plotter is returned, otherwise the Figure."""

    result = Result(source)
    fields = result.fields
    if not fields:
        raise RuntimeError("No hay campos nodales que dibujar.")

    name = field or fields[0]
    if name not in fields:
        raise KeyError(f"Campo {name!r} desconocido (disponibles: {fields}).")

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
    return Viewer.show(result.source, name, step=step, screenshot=save, off_screen=off_screen, cmap=cmap, title=title, **view_options)


class Post:

    """What `model.post` gives: the post-processing of a solved model with the model already bound."""

    def __init__(self, source):
        self._source = source

    @property
    def result(self):
        return Result(self._source)

    @property
    def fields(self):
        return self.result.fields

    def plot(self, field=None, **options):
        return plot(self._source, field, **options)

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
