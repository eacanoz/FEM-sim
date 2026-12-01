"""Preview of the mesh of a geometry for the model builder: it meshes the shape and describes the result for the viewer, with the boundaries
as separate groups of segments so that they can be coloured and picked.

gmsh keeps global state and loads native libraries, so the meshing runs in its own process (spawn) like the solves of the runs: a failure or a
slow geometry never takes the server down, and it can be given a time limit.

    preview(geometry, uploads=None, timeout=90.0)    -> dict (the format of GET /api/runs/{id}/mesh, without fields, plus boundaries)
"""

import base64
import multiprocessing
from queue import Empty

import numpy as np


class PreviewError(ValueError):
    pass


def _b64(values, dtype):

    return base64.b64encode(np.ascontiguousarray(values, dtype=dtype).tobytes()).decode('ascii')


def describe_mesh(mesh):

    """The mesh as the viewer reads it: points, triangles, element outline and the groups of boundary segments."""

    from Source.Post_processing.VTK import VTK_CELL, grid_arrays
    from femsim.server import meshview

    points, conn, element_type = grid_arrays(mesh)
    triangles, outline = meshview.surface({VTK_CELL[element_type]: conn})

    boundaries = []
    for name, edges in mesh.groups.items():
        segments = np.array([edge[:2] for edge in edges], dtype=np.int64).reshape(-1, 2)
        boundaries.append({'name': name, 'count': len(segments), 'edges': _b64(segments, '<u4')})

    sizes = np.linalg.norm(points[outline[:, 0]] - points[outline[:, 1]], axis=1) if len(outline) else np.zeros(1)

    return {
        'dim': 2, 'n_points': len(points), 'n_triangles': len(triangles), 'n_edges': len(outline), 'n_elements': len(conn),
        'element_type': element_type, 'cell_types': [element_type], 'fields': [],
        'bounds': [points.min(axis=0).tolist(), points.max(axis=0).tolist()],
        'size_min': float(sizes.min()), 'size_max': float(sizes.max()), 'geometry_id': 'preview',
        'points': _b64(points, '<f4'), 'triangles': _b64(triangles, '<u4'), 'edges': _b64(outline, '<u4'),
        'boundaries': boundaries,
    }


def _worker(geometry, uploads, queue):

    try:
        from Source import ModelBuilder
        mesh = ModelBuilder.make_mesh(geometry, uploads)
        queue.put({'ok': describe_mesh(mesh)})
    except BaseException as error:
        queue.put({'error': f"{error}" if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"})


def preview(geometry, uploads=None, timeout=90.0):

    """Meshes `geometry` (the dictionary of [geometry] with every key) in its own process and returns its description."""

    context = multiprocessing.get_context('spawn')
    queue = context.Queue()
    process = context.Process(target=_worker, args=(geometry, uploads, queue), daemon=True)
    process.start()

    try:
        answer = queue.get(timeout=timeout)
    except Empty:
        process.terminate()
        raise PreviewError(f"El mallado tardó más de {timeout:.0f} s (¿mallado demasiado fino?).") from None
    finally:
        process.join(5)
        if process.is_alive():
            process.terminate()

    if 'error' in answer:
        raise PreviewError(answer['error'])

    return answer['ok']
