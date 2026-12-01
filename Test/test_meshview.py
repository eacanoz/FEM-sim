"""Conversion of VTK files for the viewer of the interface (femsim/server/meshview.py): the surface of 2D and 3D cells of every supported type
(areas, boundary faces, edges), the fields (scalars and vectors, NaN), ASCII and binary files, errors, the series of a run and the endpoints.

Run from the project root:  python Test/test_meshview.py
"""

import base64
import os
import sys
import tempfile
import traceback

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient

from femsim.server import meshview
from femsim.server.app import create_app
from Source.Post_processing.VTK import write_pvd, write_vtu
from Source.Pre_processing.Mesh import Mesh
from Source.enums import ElementType

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def decode(text, dtype, shape=None):
    array = np.frombuffer(base64.b64decode(text), dtype=dtype)
    return array if shape is None else array.reshape(shape)


def mesh_2d(element=ElementType.quadrilateral, order=1):
    mesh = Mesh()
    mesh.generate2DMesh((2.0, 1.0), (4, 2), element, order=order)
    return mesh


def mesh_3d(element=ElementType.hexahedron, order=1):
    mesh = Mesh()
    mesh.generate3DMesh((1.0, 1.0, 1.0), (2, 2, 2), element, order=order)
    return mesh


def converted(mesh, fields=None, binary=None, **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        path = write_vtu(os.path.join(tmp, 'm.vtu'), mesh, fields or {}, binary=binary)
        return meshview.mesh_json(path, **kwargs)


def area_of(result):
    """Area of the triangles (3D: the sum of the areas of the surface) and the points as an array."""
    points = decode(result['points'], '<f4', (-1, 3)).astype(float)
    triangles = decode(result['triangles'], '<u4', (-1, 3)).astype(int)
    a, b, c = (points[triangles[:, i]] for i in range(3))
    return np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2, points, triangles


def test_2d_cells_cover_their_area():
    for element, order in ((ElementType.quadrilateral, 1), (ElementType.triangle, 1), (ElementType.quadrilateral, 2), (ElementType.triangle, 2)):
        for binary in (False, True):
            result = converted(mesh_2d(element, order), binary=binary)
            area, points, triangles = area_of(result)
            assert abs(area - 2.0) < 1e-6, (element, order, area)
            assert result['dim'] == 2 and result['bounds'] == [[0.0, 0.0, 0.0], [2.0, 1.0, 0.0]]
            assert triangles.max() < result['n_points'] and result['n_triangles'] == len(triangles)
    # a quadratic cell is drawn through its mid nodes: 4 triangles per tri6, 8 per quad9
    assert converted(mesh_2d(ElementType.quadrilateral, 2))['n_triangles'] == 8 * 8
    triangles = mesh_2d(ElementType.triangle, 2)
    assert converted(triangles)['n_triangles'] == 4 * len(triangles.conn)


def test_3d_cells_show_only_the_boundary():
    for element, order in ((ElementType.hexahedron, 1), (ElementType.hexahedron, 2), (ElementType.tetrahedron, 1), (ElementType.tetrahedron, 2)):
        result = converted(mesh_3d(element, order))
        area, points, triangles = area_of(result)
        assert abs(area - 6.0) < 1e-5, (element, order, area)               # the six faces of the unit cube, no interior faces
        assert result['dim'] == 3 and result['bounds'] == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
        on_surface = np.any((points < 1e-6) | (points > 1 - 1e-6), axis=1)
        assert on_surface[np.unique(triangles)].all(), (element, order)     # every triangle node is on the cube surface

    # hex8: 6 faces x 4 cells x 2 triangles; the outline: 12 segments of the 2x2 grid on each face, those of the 12 cube edges (2 each) shared
    hexes = converted(mesh_3d(ElementType.hexahedron, 1))
    assert hexes['n_triangles'] == 6 * 4 * 2 and hexes['n_edges'] == 6 * 12 - 12 * 2
    assert hexes['cell_types'] == ['hex8']


def test_fields_scalar_vector_and_nan():
    mesh = mesh_2d()
    n = len(mesh.coords)
    t = np.linspace(-1.0, 3.0, n)
    t[2] = np.nan
    v = np.column_stack([np.arange(n, dtype=float), -np.ones(n)])
    result = converted(mesh, {'T': t, 'u': v})
    fields = {f['name']: f for f in result['fields']}
    assert list(fields) == ['T', 'u', 'u_x', 'u_y']
    assert fields['T']['min'] == -1.0 and fields['T']['max'] == 3.0           # the range ignores NaN
    assert np.isnan(decode(fields['T']['data'], '<f4')[2])
    assert fields['u']['vector'] and abs(fields['u']['max'] - np.hypot(n - 1, 1)) < 1e-4
    assert fields['u_y']['min'] == fields['u_y']['max'] == -1.0 and 'vector' not in fields['u_x']

    nothing = converted(mesh, {'q': np.full(n, np.nan)})['fields'][0]
    assert nothing['min'] is None and nothing['max'] is None

    # in 3D the z component of a vector appears only if it is not zero
    mesh3 = mesh_3d()
    n3 = len(mesh3.coords)
    names = [f['name'] for f in converted(mesh3, {'w': np.column_stack([np.ones(n3), np.zeros(n3), np.zeros(n3)])})['fields']]
    assert names == ['w', 'w_x', 'w_y']
    names = [f['name'] for f in converted(mesh3, {'w': np.column_stack([np.ones(n3), np.zeros(n3), np.ones(n3)])})['fields']]
    assert names == ['w', 'w_x', 'w_y', 'w_z']


def test_geometry_can_be_left_out_and_results_are_cached():
    mesh = mesh_2d()
    with tempfile.TemporaryDirectory() as tmp:
        path = write_vtu(os.path.join(tmp, 'm.vtu'), mesh, {'a': np.arange(len(mesh.coords), dtype=float)})
        full = meshview.mesh_json(path)
        light = meshview.mesh_json(path, geometry=False)
        assert light['points'] is None and light['triangles'] is None and light['edges'] is None
        assert light['fields'] == full['fields'] and full['points'] and full['n_points'] == light['n_points']

        # the id of the geometry: the same for another step on the same mesh, different for another mesh (the client asks again for it)
        same = write_vtu(os.path.join(tmp, 'm2.vtu'), mesh, {'a': np.zeros(len(mesh.coords))})
        other = write_vtu(os.path.join(tmp, 'm3.vtu'), mesh_2d(ElementType.triangle), {})
        assert meshview.mesh_json(same)['geometry_id'] == full['geometry_id'] == light['geometry_id']
        assert meshview.mesh_json(other)['geometry_id'] != full['geometry_id']


def test_a_real_surface_mesh_in_space():
    # Filling_Box_3D.vtu: the filling of a plate as triangles in 3D (Example_Filling_Box_3D.py)
    path = os.path.join(ROOT, 'Filling_Box_3D.vtu')
    result = meshview.mesh_json(path)
    assert result['dim'] == 3 and result['cell_types'] == ['tri3'] and result['n_points'] == 1850 and result['n_triangles'] == 3582
    assert [f['name'] for f in result['fields']] == ['fill_time', 'pressure', 'frozen_fraction', 'gap']
    assert decode(result['triangles'], '<u4').max() < 1850


def test_wrong_files_are_reported():
    with tempfile.TemporaryDirectory() as tmp:
        def fails(text, *words):
            path = os.path.join(tmp, 'x.vtu')
            open(path, 'w').write(text)
            try:
                meshview.read_vtu(path)
            except meshview.VtuError as error:
                for word in words:
                    assert word in str(error), (word, str(error))
            else:
                raise AssertionError(text)

        fails('esto no es xml', 'XML')
        fails('<VTKFile type="PolyData"/>', 'UnstructuredGrid')
        fails('<VTKFile type="UnstructuredGrid" compressor="vtkZLibDataCompressor"/>', 'comprimido')
        fails('<VTKFile type="UnstructuredGrid"><UnstructuredGrid></UnstructuredGrid></VTKFile>', 'Piece')


def test_series_of_a_run():
    with tempfile.TemporaryDirectory() as tmp:
        mesh = mesh_2d()
        for name in ('a_0000.vtu', 'a_0001.vtu', 'sola.vtu'):
            write_vtu(os.path.join(tmp, name), mesh, {})
        write_pvd(os.path.join(tmp, 'a.pvd'), [(0.5, os.path.join(tmp, 'a_0001.vtu')), (0.0, os.path.join(tmp, 'a_0000.vtu'))])
        files = sorted(os.listdir(tmp))
        series = meshview.field_series(tmp, files)
        assert [s['id'] for s in series] == ['a.pvd', 'sola.vtu']
        assert series[0]['steps'] == [{'file': 'a_0000.vtu', 'time': 0.0}, {'file': 'a_0001.vtu', 'time': 0.5}]    # in time order
        assert series[1]['steps'] == [{'file': 'sola.vtu', 'time': None}] and series[1]['title'] == 'sola'


def test_endpoints():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        run = client.post('/api/runs', json={'case': {'type': 'slit_die', 'material': {'file': 'POLYFORT_FPP30GFC_K1079'},
                                                      'geometry': {'nx': 20, 'ny': 6}, 'process': {'flow_rate': 5e-5},
                                                      'output': {'vtk': True}}}).json()
        import time
        while client.get(f"/api/runs/{run['id']}").json()['status'] in ('queued', 'running'):
            time.sleep(0.3)
        assert client.get(f"/api/runs/{run['id']}").json()['status'] == 'done'

        series = client.get(f"/api/runs/{run['id']}/fields").json()
        assert len(series) == 1 and series[0]['steps'][0]['time'] is None
        file = series[0]['steps'][0]['file']
        mesh = client.get(f"/api/runs/{run['id']}/mesh", params={'file': file}).json()
        names = [f['name'] for f in mesh['fields']]
        assert mesh['dim'] == 2 and {'p', 'T', 'u', 'u_x'} <= set(names), names
        assert mesh['n_triangles'] == 2 * 20 * 6

        light = client.get(f"/api/runs/{run['id']}/mesh", params={'file': file, 'geometry': 'false'}).json()
        assert light['points'] is None and len(light['fields']) == len(mesh['fields'])

        assert client.get(f"/api/runs/{run['id']}/mesh", params={'file': 'no_existe.vtu'}).status_code == 404
        assert client.get(f"/api/runs/{run['id']}/mesh", params={'file': '../../x.vtu'}).status_code == 404
        assert client.get(f"/api/runs/{run['id']}/mesh", params={'file': f"{run['name'] or 'demo'}_results.json"}).status_code == 404
        assert client.get('/api/runs/inexistente/fields').status_code == 404

        open(os.path.join(tmp, run['id'], 'roto.vtu'), 'w').write('no es xml')
        bad = client.get(f"/api/runs/{run['id']}/mesh", params={'file': 'roto.vtu'})
        assert bad.status_code == 422 and 'roto.vtu' in bad.json()['detail']


def test_injection_writes_a_vtu_with_its_fields():
    with tempfile.TemporaryDirectory() as tmp:
        from Source import Cases
        case = {'type': 'injection', 'name': 'placa', 'material': {'file': 'POLYFORT_FPP30GFC_K1079'},
                'geometry': {'element_size': 1e-2}, 'process': {'fill_time': 1.0}, 'output': {'vtk': True}}
        record = Cases.run_case(case, output=tmp)[0]
        assert os.path.basename(record['results']['vtk']) == 'placa.vtu'
        result = meshview.mesh_json(os.path.join(tmp, 'placa.vtu'))
        assert [f['name'] for f in result['fields']] == ['fill_time', 'pressure', 'fill_factor', 'frozen_fraction']
        fields = {f['name']: f for f in result['fields']}
        assert fields['fill_factor']['max'] == 1.0 and fields['pressure']['max'] > 0
        assert 0.9 < fields['fill_time']['max'] <= 1.0 + 1e-6                 # the last node fills at the fill time


if __name__ == "__main__":
    tests = [test_2d_cells_cover_their_area, test_3d_cells_show_only_the_boundary, test_fields_scalar_vector_and_nan,
             test_geometry_can_be_left_out_and_results_are_cached, test_a_real_surface_mesh_in_space, test_wrong_files_are_reported,
             test_series_of_a_run, test_endpoints, test_injection_writes_a_vtu_with_its_fields]
    failed = 0
    for t in tests:
        try:
            t()
            print("PASS ", t.__name__)
        except Exception as e:
            traceback.print_exc()
            failed += 1
            print("FAIL ", t.__name__, repr(e))
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
