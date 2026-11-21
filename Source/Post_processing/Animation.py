"""Animation of a transient solution in one call: a GIF (always possible) or an MP4 (needs `pip install imageio-ffmpeg`).

    from Source.Post_processing.Animation import animate

    animate(model, 'T', 'enfriamiento.gif')                    # every stored step, fps = 10, one color scale for all the frames
    animate(model, 'u', 'flujo.gif', every=5, fps=15)          # one step out of five
    animate(model, 'T', 'T.mp4', steps=range(0, 100, 2))       # chosen steps
    animate(model, 'T', 'T.gif', title='T, t = {t:.3g} s')     # {t} is the time, {step} the index of the frame
    model.post.animate('T', 'T.gif')                           # the same, from the model

1D draws the curve, 2D the filled contour (r-z in an axisymmetric model) and 3D uses pyvista off screen (needs it installed); nothing
opens a window. fixed_range=True (default) keeps the color scale (or the y axis in 1D) the same in every frame so that the
evolution can be compared; with False each frame is scaled by itself. Returns the path.
"""

import os
import tempfile

import numpy as np

from Source.Post_processing import Fields, Plot
from Source.Post_processing.Result import Result

VIDEO_HINT = "Para escribir MP4 instale imageio-ffmpeg (pip install imageio-ffmpeg, o pip install femsim[video]); un .gif no necesita nada mas."


def _frame_indices(result, steps, every):

    if result.n_steps < 2:
        raise ValueError("La solucion es estacionaria: no hay pasos de tiempo que animar.")

    if steps is None:
        indices = list(range(0, result.n_steps, int(every)))
    else:
        indices = [result.step_index(s) for s in steps]

    if not indices:
        raise ValueError("No hay fotogramas: revise steps o every.")

    return indices


def _title(template, result, index, name):

    time = result.time_of(index)
    if template is None:
        return f"{name}, t = {time:.4g}"

    return template.format(t=time, step=index)


def _frames_matplotlib(result, name, indices, component, bounds, levels, cmap, title, figsize, dpi):

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=figsize, dpi=dpi, layout='constrained')
    canvas = FigureCanvasAgg(figure)
    low, high = bounds if bounds is not None else (None, None)

    for index in indices:
        figure.clear()
        ax = figure.add_subplot()
        text = _title(title, result, index, name)

        if result.dimension == 1:
            Plot._plot_1d(result, name, [index], component, ax, text)
            if bounds is not None:
                pad = 0.05 * max(high - low, 1e-300)
                ax.set_ylim(low - pad, high + pad)
        else:
            Plot._plot_2d(result, name, index, component, ax, levels, low, high, cmap, text, False)

        canvas.draw()
        yield np.asarray(canvas.buffer_rgba())[..., :3].copy()


def _frames_pyvista(result, name, indices, component, bounds, cmap, title, view_options):

    from PIL import Image
    from Source.Post_processing import Viewer

    if component not in (None, 'magnitude'):
        raise NotImplementedError("En 3D se anima el campo escalar o la magnitud del vector.")
    if not Viewer.available():
        raise ImportError("Animar una malla 3D necesita pyvista. " + Viewer.INSTALL_HINT)

    with tempfile.TemporaryDirectory() as folder:
        png = os.path.join(folder, 'frame.png')
        for index in indices:
            Viewer.show(result, name, step=index, screenshot=png, cmap=cmap or Fields.colormap(name), title=_title(title, result, index, name),
                        clim=bounds, **view_options)
            with Image.open(png) as image:
                yield np.asarray(image.convert('RGB')).copy()


def write_frames(path, frames, fps=10):

    """Writes RGB frames (arrays (h, w, 3)) as a GIF or an MP4 according to the extension of path. Returns the path."""

    extension = os.path.splitext(path)[1].lower()
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)

    if extension == '.gif':
        from PIL import Image

        images = [Image.fromarray(frame).convert('P', palette=Image.ADAPTIVE, colors=256) for frame in frames]
        if not images:
            raise ValueError("No hay fotogramas que escribir.")
        images[0].save(path, save_all=True, append_images=images[1:], duration=int(round(1000.0 / fps)), loop=0, optimize=False)
        return path

    if extension in ('.mp4', '.mov', '.avi', '.mkv'):
        try:
            import imageio.v2 as imageio
            writer = imageio.get_writer(path, fps=fps)
        except Exception as error:                                   # imageio or its ffmpeg plugin is missing
            raise ImportError(f"No se pudo abrir el escritor de video ({error}). " + VIDEO_HINT) from None

        count = 0
        with writer:
            for frame in frames:
                height, width = frame.shape[0] // 2 * 2, frame.shape[1] // 2 * 2          # codecs need even sizes
                writer.append_data(np.ascontiguousarray(frame[:height, :width]))
                count += 1
        if count == 0:
            raise ValueError("No hay fotogramas que escribir.")
        return path

    raise ValueError(f"Formato {extension!r} no soportado: use .gif o .mp4.")


def animate(source, field, path, steps=None, every=1, fps=10, component='magnitude', fixed_range=True, levels=24, cmap=None,
            title=None, figsize=(6.0, 4.5), dpi=100, **view_options):

    """Writes the evolution of a field of a transient solution as a GIF or MP4 and returns path. steps: indices of the frames
    (default all); every: take one step out of n. title: text with {t} and {step}. 1D/2D options: levels, cmap, figsize, dpi;
    3D: view_options go to Viewer.show (warp, cut, show_edges)."""

    result = Result(source)

    name = field or result.fields[0]
    if not result.has(name):
        raise KeyError(f"Campo {name!r} desconocido (disponibles: {result.available_fields}).")
    if component not in (None, 'magnitude') and not result.is_vector(name):
        raise ValueError(f"El campo {name!r} es escalar: component no aplica.")

    indices = _frame_indices(result, steps, every)
    extension = os.path.splitext(path)[1].lower()
    if extension not in ('.gif', '.mp4', '.mov', '.avi', '.mkv'):
        raise ValueError(f"Formato {extension!r} no soportado: use .gif o .mp4.")

    bounds = result.value_range(name, component, steps=indices) if fixed_range else None

    if result.dimension == 3 or not result.is_planar:
        frames = _frames_pyvista(result, name, indices, component, bounds, cmap, title, view_options)
    else:
        frames = _frames_matplotlib(result, name, indices, component, bounds, levels, cmap, title, figsize, dpi)

    return write_frames(path, frames, fps)


def animate_filling(source, path, field='fill_time', n_frames=30, fps=10, levels=24, cmap=None, title=None, figsize=(6.0, 4.5), dpi=100):

    """GIF/MP4 of the advance of the melt front in a cavity (an InjectionCase after run(), or a HeleShawFilling): in each frame the
    field (default the fill time, so the colors are the isochrones) is drawn only where the melt has arrived by then. The other
    fields (p, T, ...) are the final ones, shown as the front reaches them. n_frames equally spaced instants up to the last node
    filled; title: text with {t}. Returns path."""

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    result = Result(source)
    if not result._filling:
        raise TypeError("animate_filling espera un InjectionCase o un HeleShawFilling (un modelo transitorio se anima con animate).")
    if result.dimension != 2 and not (result.dimension == 3 and result.is_planar):
        raise NotImplementedError("animate_filling dibuja la planta 2D de la cavidad.")
    if not result.has(field):
        raise KeyError(f"Campo {field!r} desconocido (disponibles: {result.available_fields}).")

    arrival = result.field('fill_time')
    if not np.isfinite(arrival).any() or np.nanmax(arrival) <= 0.0:
        raise ValueError("El llenado no avanzo: no hay frente que animar (llame a run() antes).")

    values = result.field(field)
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    instants = np.linspace(0.0, float(np.nanmax(arrival)), int(n_frames) + 1)[1:]

    def frames():
        figure = Figure(figsize=figsize, dpi=dpi, layout='constrained')
        canvas = FigureCanvasAgg(figure)
        for t in instants:
            figure.clear()
            ax = figure.add_subplot()
            text = title.format(t=t) if title else f"{field}, t = {t:.4g} s"
            Plot._plot_2d(result, field, None, 'magnitude', ax, levels, low, high, cmap, text, False, hide=~(arrival <= t))
            canvas.draw()
            yield np.asarray(canvas.buffer_rgba())[..., :3].copy()

    return write_frames(path, frames(), fps)
