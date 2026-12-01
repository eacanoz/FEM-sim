"""From a VTK XML file (.vtu, what Source/Post_processing/VTK.py writes and ParaView reads) to what a browser draws: the surface of the mesh
as triangles, the outline as segments and the nodal fields, as base64 arrays of float32 / uint32 that JavaScript views as typed arrays.

    read_vtu(path)                   -> points (n, 3), cells {vtk type: connectivity (nel, nne)}, fields {name: (n,) or (n, k)}
    surface(points, cells)           -> triangles (nt, 3), edges (ne, 2): 2D cells as they are, 3D cells their boundary faces
    mesh_json(path, geometry=True)   -> the dictionary of GET /api/runs/{id}/mesh
    field_series(directory, files)   -> the .vtu files of a run grouped as time series (.pvd collections) or single files

Quadratic cells are drawn subdivided through their mid nodes (a tri6 gives 4 triangles, a hex27 face 8), so the field of a quadratic solution
is shown at its nodes and not only at the corners. Only uncompressed VTU is read (ASCII or base64 binary, as written by femsim).
"""

import base64
import hashlib
import os
import posixpath
import xml.etree.ElementTree as ET

import numpy as np

# VTK cell type -> (number of nodes, kind)
CELLS = {3: (2, 'line2'), 5: (3, 'tri3'), 9: (4, 'quad4'), 22: (6, 'tri6'), 28: (9, 'quad9'), 10: (4, 'tet4'), 12: (8, 'hex8'),
         24: (10, 'tet10'), 29: (27, 'hex27')}

_DTYPES = {'Float64': '<f8', 'Float32': '<f4', 'Int64': '<i8', 'Int32': '<i4', 'Int16': '<i2', 'Int8': 'i1', 'UInt64': '<u8',
           'UInt32': '<u4', 'UInt16': '<u2', 'UInt8': 'u1'}

# Faces of the 3D cells by corner nodes (VTK order), in the order of the face centres of the triquadratic hexahedron
_TET_FACES = ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))
_HEX_FACES = ((0, 3, 7, 4), (1, 2, 6, 5), (0, 1, 5, 4), (3, 2, 6, 7), (0, 1, 2, 3), (4, 5, 6, 7))
_TET10_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
_HEX27_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))

# How a face with nodes [corners..., edge mid nodes..., centre] is cut into triangles
_TRI = ((0, 1, 2),)
_QUAD = ((0, 1, 2), (0, 2, 3))
_TRI6 = ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5))
_QUAD9 = tuple(t for q in ((0, 4, 8, 7), (4, 1, 5, 8), (8, 5, 2, 6), (7, 8, 6, 3)) for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])))


class VtuError(ValueError):
    pass


# ----- reading -----

def _array(element, header_size):

    kind = element.get('type')
    if kind not in _DTYPES:
        raise VtuError(f"Tipo de dato VTK no soportado: {kind}.")
    components = int(element.get('NumberOfComponents', 1))
    text = (element.text or '').strip()

    if element.get('format', 'ascii') == 'binary':
        raw = base64.b64decode(text)
        size = int.from_bytes(raw[:header_size], 'little')
        data = np.frombuffer(raw[header_size:header_size + size], dtype=_DTYPES[kind])
    elif element.get('format') == 'ascii':
        data = np.array(text.split(), dtype=_DTYPES[kind].lstrip('<'))
    else:
        raise VtuError(f"Formato de datos VTK no soportado: {element.get('format')} (se leen ascii y binary en base64).")

    return data.reshape(-1, components) if components > 1 else data


def read_vtu(path):

    """(points (n, 3), cells {vtk type: (nel, nne) connectivity}, fields {name: (n,) or (n, k)}) of an UnstructuredGrid file."""

    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as error:
        raise VtuError(f"XML invalido: {error}") from None

    if root.tag != 'VTKFile' or root.get('type') != 'UnstructuredGrid':
        raise VtuError("No es un VTKFile de tipo UnstructuredGrid.")
    if root.get('compressor'):
        raise VtuError("El archivo esta comprimido (compressor): guardelo sin compresion (ParaView: Compressor = None).")

    header = 8 if root.get('header_type') == 'UInt64' else 4
    pieces = root.findall('./UnstructuredGrid/Piece')
    if len(pieces) != 1:
        raise VtuError("Se esperaba un solo Piece.")
    piece = pieces[0]

    points = piece.find('./Points/DataArray')
    if points is None:
        raise VtuError("Sin Points.")
    points = _array(points, header).astype(float).reshape(-1, 3)

    arrays = {a.get('Name'): a for a in piece.findall('./Cells/DataArray')}
    try:
        connectivity = _array(arrays['connectivity'], header).astype(np.int64)
        offsets = _array(arrays['offsets'], header).astype(np.int64)
        types = _array(arrays['types'], header).astype(np.int64)
    except KeyError as error:
        raise VtuError(f"Faltan las celdas ({error}).") from None

    starts = np.concatenate([[0], offsets[:-1]])
    cells = {}
    for t in np.unique(types):
        if t not in CELLS:
            raise VtuError(f"Tipo de celda VTK {t} no soportado (soportados: {sorted(CELLS)}).")
        nne = CELLS[t][0]
        select = np.nonzero(types == t)[0]
        if np.any(offsets[select] - starts[select] != nne):
            raise VtuError(f"Celdas de tipo {t} con un numero de nodos distinto de {nne}.")
        cells[int(t)] = connectivity[starts[select][:, None] + np.arange(nne)]

    fields = {}
    for a in piece.findall('./PointData/DataArray'):
        values = _array(a, header).astype(float)
        if len(values) == len(points):
            fields[a.get('Name')] = values

    return points, cells, fields


# ----- the surface -----

def _faces_of(kind):

    """[(local node list, triangulation)] of the faces of a 3D cell, nodes ordered as corners, edge mids, centre."""

    if kind in ('tet4', 'tet10'):
        faces = [(list(f), _TRI) for f in _TET_FACES]
        if kind == 'tet10':
            index = {frozenset(e): 4 + k for k, e in enumerate(_TET10_EDGES)}
            faces = [(list(f) + [index[frozenset((f[i], f[(i + 1) % 3]))] for i in range(3)], _TRI6) for f in _TET_FACES]
        return faces

    faces = [(list(f), _QUAD) for f in _HEX_FACES]
    if kind == 'hex27':
        index = {frozenset(e): 8 + k for k, e in enumerate(_HEX27_EDGES)}
        faces = [(list(f) + [index[frozenset((f[i], f[(i + 1) % 4]))] for i in range(4)] + [20 + n], _QUAD9) for n, f in enumerate(_HEX_FACES)]
    return faces


def _outline(corners):

    """Unique segments between the consecutive corners of faces (nf, k)."""

    k = corners.shape[1]
    pairs = np.concatenate([corners[:, [i, (i + 1) % k]] for i in range(k)])
    return np.unique(np.sort(pairs, axis=1), axis=0)


def surface(cells):

    """(triangles (nt, 3), edges (ne, 2)) of the cells: 2D cells are drawn as they are, 3D cells by their boundary faces (the faces that
    belong to a single cell)."""

    triangles, edges = [], []

    for t, conn in cells.items():
        kind = CELLS[t][1]

        if kind == 'line2':
            edges.append(conn)
        elif kind in ('tri3', 'quad4', 'tri6', 'quad9'):
            cut = {'tri3': _TRI, 'quad4': _QUAD, 'tri6': _TRI6, 'quad9': _QUAD9}[kind]
            triangles += [conn[:, list(tri)] for tri in cut]
            edges.append(_outline(conn[:, :3 if kind in ('tri3', 'tri6') else 4]))
        else:
            faces = _faces_of(kind)
            corner_count = 3 if kind.startswith('tet') else 4
            keys = np.concatenate([np.sort(conn[:, f[:corner_count]], axis=1) for f, _ in faces])
            _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
            outer = (counts[inverse.reshape(-1)] == 1).reshape(len(faces), len(conn))

            for (nodes, cut), mask in zip(faces, outer):
                if not mask.any():
                    continue
                face = conn[mask][:, nodes]
                triangles += [face[:, list(tri)] for tri in cut]
                edges.append(_outline(face[:, :corner_count]))

    tri = np.concatenate(triangles) if triangles else np.zeros((0, 3), dtype=np.int64)
    seg = np.unique(np.sort(np.concatenate(edges), axis=1), axis=0) if edges else np.zeros((0, 2), dtype=np.int64)

    return tri, seg


# ----- what the browser gets -----

def _b64(values, dtype):

    return base64.b64encode(np.ascontiguousarray(values, dtype=dtype).tobytes()).decode('ascii')


def _field(name, values):

    finite = values[np.isfinite(values)]
    return {'name': name, 'min': float(finite.min()) if finite.size else None, 'max': float(finite.max()) if finite.size else None,
            'data': _b64(values, '<f4')}


def field_list(fields, dim):

    """The fields for the viewer: scalars as they are; a vector as its magnitude and its components (z only if it is not zero)."""

    shown = []
    for name, values in fields.items():
        if values.ndim == 1:
            shown.append(_field(name, values))
            continue
        shown.append({**_field(name, np.linalg.norm(values, axis=1)), 'vector': True})
        for c, axis in enumerate('xyz'[:values.shape[1]]):
            if c < 2 or (dim == 3 and np.any(values[:, c] != 0)):
                shown.append(_field(f"{name}_{axis}", values[:, c]))

    return shown


_CACHE = {}


def mesh_json(path, geometry=True):

    """The mesh of a .vtu for the viewer. geometry=False leaves out the points, triangles and edges (the next steps of a time series on the
    same mesh); the fields always come."""

    stat = os.stat(path)
    key = (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)
    if key not in _CACHE:
        if len(_CACHE) >= 6:
            _CACHE.pop(next(iter(_CACHE)))
        points, cells, fields = read_vtu(path)
        triangles, edges = surface(cells)

        extent = points.max(axis=0) - points.min(axis=0) if len(points) else np.zeros(3)
        dim = 3 if extent[2] > 1e-9 * max(extent.max(), 1e-300) else 2

        geometry_id = hashlib.md5(points.astype('<f4').tobytes() + triangles.astype('<u4').tobytes()).hexdigest()[:12]

        _CACHE[key] = {
            'geometry_id': geometry_id,       # equal for the steps of a series on the same mesh: the client asks for the geometry only when it changes
            'dim': dim, 'n_points': len(points), 'n_triangles': len(triangles),
            'bounds': [points.min(axis=0).tolist(), points.max(axis=0).tolist()] if len(points) else None,
            'cell_types': sorted(CELLS[t][1] for t in cells), 'fields': field_list(fields, dim),
            'points': _b64(points, '<f4'), 'triangles': _b64(triangles, '<u4'), 'edges': _b64(edges, '<u4'), 'n_edges': len(edges),
        }

    mesh = dict(_CACHE[key])
    if not geometry:
        for name in ('points', 'triangles', 'edges'):
            mesh[name] = None

    return mesh


# ----- the series of a run -----

def field_series(directory, files):

    """The result files of a run that the viewer can open, as [{'id', 'title', 'steps': [{'file', 'time'}]}]: a .pvd collection is one series
    (its steps in time order), a .vtu that no collection lists is a series of one step. `files` are the relative paths of the run."""

    available = set(files)
    series, used = [], set()

    for path in sorted(f for f in files if f.lower().endswith('.pvd')):
        try:
            root = ET.parse(os.path.join(directory, path)).getroot()
        except (ET.ParseError, OSError):
            continue
        steps = []
        for item in root.iter('DataSet'):
            file = posixpath.normpath(posixpath.join(posixpath.dirname(path), item.get('file', '')))
            if file in available:
                steps.append({'file': file, 'time': float(item.get('timestep', 0.0))})
                used.add(file)
        if steps:
            series.append({'id': path, 'title': posixpath.splitext(posixpath.basename(path))[0], 'steps': sorted(steps, key=lambda s: s['time'])})

    for path in sorted(f for f in files if f.lower().endswith('.vtu') and f not in used):
        series.append({'id': path, 'title': posixpath.splitext(posixpath.basename(path))[0], 'steps': [{'file': path, 'time': None}]})

    return series
