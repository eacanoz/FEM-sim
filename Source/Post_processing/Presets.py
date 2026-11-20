"""Ready-made views of the two kinds of simulation FEM-sim runs most: a flow (velocity, pressure, shear rate) and the filling of a mold.

    from Source.Post_processing.Presets import flow, injection, streamlines

    flow(model)                     # speed with streamlines, pressure, shear rate, viscosity and vorticity, whichever the model has
    streamlines(model, ax=ax)       # the streamlines alone, over the speed
    injection(case)                 # an InjectionCase or HeleShawFilling: isochrones, pressure, temperature, frozen layer,
                                    # crystallinity (the ones it has) and the gate pressure and clamp force curves
    model.post.flow()               # the same from the model; case.post.injection() from an injection case

Every function returns the matplotlib Figure, shows the window only with an interactive backend (show=None) and writes an image with
save='x.png'. Vorticity, divergence and the shear rate are derived from the velocity when the model does not store them
(Result.derived fields), so any 2D flow gets them.
"""

import numpy as np

from Source.Post_processing import Analysis, Fields
from Source.Post_processing.Plot import _finish, _plot_2d, _pyplot
from Source.Post_processing.Result import Result


def _require_2d(result, what):

    if result.dimension != 2 and not (result.dimension == 3 and result.is_planar):
        raise NotImplementedError(f"{what} es 2D: en 3D dibuje cada campo con plot() (o animate()).")


def streamlines(source, field='u', step=None, ax=None, n=80, density=1.4, background=True, color='k', cmap=None, levels=24):

    """Streamlines of a 2D vector field (default the velocity) over its magnitude (background=False: only the lines). The field is
    sampled on a regular grid of n points across the part; the grid points outside the mesh are left blank. Returns the Figure."""

    result = Result(source)
    _require_2d(result, "streamlines")
    if not result.has(field) or not result.is_vector(field):
        raise ValueError(f"streamlines necesita un campo vectorial (disponibles: {result.available_fields}).")

    plt = _pyplot()
    figure, ax = (ax.figure, ax) if ax is not None else plt.subplots()

    if background:
        _plot_2d(result, field, step, 'magnitude', ax, levels, None, None, cmap, None, False)

    coords = result.mesh.coords[:, :2]
    (x0, y0), (x1, y1) = coords.min(axis=0), coords.max(axis=0)
    nx = int(n)
    ny = max(8, int(round(n * (y1 - y0) / max(x1 - x0, 1e-300))))
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    points = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)

    components = [Analysis.sample(result, field, points, step, component=k).reshape(ny, nx) for k in (0, 1)]
    mask = np.isnan(components[0]) | np.isnan(components[1])
    u, v = (np.ma.array(np.where(mask, 0.0, c), mask=mask) for c in components)

    ax.streamplot(xs, ys, u, v, color=color if background else 'tab:blue', density=density, linewidth=0.8, arrowsize=0.8)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect('equal')
    if not background:
        ax.set_xlabel("r [m]" if result.axisymmetric else "x [m]")
        ax.set_ylabel("z [m]" if result.axisymmetric else "y [m]")

    return figure


def flow(source, step=None, field='u', show=None, save=None, levels=24):

    """Overview of a 2D flow at one step (default the last): the speed with streamlines and, of the pressure, shear rate, viscosity
    and vorticity, the ones the model has or can derive. Returns the Figure."""

    result = Result(source)
    _require_2d(result, "flow()")
    if not result.has(field):
        raise ValueError(f"El modelo no tiene el campo {field!r} (disponibles: {result.available_fields}).")

    others = [name for name in ('p', 'shear_rate', 'viscosity', 'vorticity') if result.has(name)]
    panels = [field] + others
    rows = (len(panels) + 1) // 2

    plt = _pyplot()
    figure, axes = plt.subplots(rows, 2, figsize=(12.4, 3.7 * rows), squeeze=False, constrained_layout=True)

    streamlines(result, field, step, ax=axes[0, 0], levels=levels)
    axes[0, 0].set_title(f"|{field}| y lineas de corriente")
    for ax, name in zip(axes.ravel()[1:], others):
        _plot_2d(result, name, step, 'magnitude', ax, levels, None, None, None, None, False)
        ax.set_title(name)
    for ax in axes.ravel()[len(panels):]:
        ax.axis('off')

    time = result.time_of(step)
    if time is not None:
        figure.suptitle(f"t = {time:.4g}")

    _finish(figure, show, save)

    return figure


def injection(source, isochrones=10, show=None, save=None, levels=24):

    """Overview of the filling of a cavity (an InjectionCase after run(), or a HeleShawFilling): the fill-time isochrones, the
    pressure, and when the model has them the mean temperature, the frozen fraction and the crystallinity; below, the pressure at the
    gate against time and the clamp force (or the filled volume). Returns the Figure."""

    result = Result(source)
    _require_2d(result, "injection()")
    if not result._filling:
        raise TypeError("injection() espera un InjectionCase o un HeleShawFilling.")

    filling, case = result.source, result.case
    names = [n for n in ('fill_time', 'p', 'T', 'frozen_fraction', 'crystallinity') if n in result.fields]
    history = list(getattr(filling, 'history', []) or [])

    rows = (len(names) + 1) // 2
    plt = _pyplot()
    figure = plt.figure(figsize=(12.4, 3.7 * (rows + (1 if history else 0))), constrained_layout=True)
    grid = figure.add_gridspec(rows + (1 if history else 0), 2)

    for index, name in enumerate(names):
        ax = figure.add_subplot(grid[index // 2, index % 2])
        _plot_2d(result, name, None, 'magnitude', ax, levels, None, None, None, Fields.label(name), False)
        if name == 'fill_time':
            values = result.field('fill_time')
            finite = np.isfinite(values)
            if finite.any() and np.ptp(values[finite]) > 0:
                ax.tricontour(result.mesh.triangulation(), np.where(finite, values, np.nanmax(values)),
                              levels=np.linspace(0.0, np.nanmax(values), int(isochrones) + 1)[1:-1], colors='k', linewidths=0.5)
        if name in ('p', 'T', 'frozen_fraction', 'crystallinity'):
            ax.set_title(Fields.label(name) + ' (al final)')

    if history:
        data = np.array([[row[0], row[1], row[2]] for row in history], dtype=float)
        ax = figure.add_subplot(grid[rows, 0])
        ax.plot(data[:, 0], data[:, 2] / 1e6)
        ax.set_xlabel("tiempo [s]")
        ax.set_ylabel("presion en la entrada [MPa]")
        ax.grid(alpha=0.3)

        ax = figure.add_subplot(grid[rows, 1])
        clamp = np.array(getattr(case, 'clamp_history', []) or [], dtype=float)
        if clamp.size:
            ax.plot(clamp[:, 0], clamp[:, 1] / 1e3)
            ax.set_ylabel("fuerza de cierre [kN]")
        else:
            ax.plot(data[:, 0], data[:, 1] * 1e6)
            ax.set_ylabel("volumen llenado [cm3]")
        ax.set_xlabel("tiempo [s]")
        ax.grid(alpha=0.3)

    _finish(figure, show, save)

    return figure
