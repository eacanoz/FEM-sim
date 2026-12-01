"""The model builder in the server (femsim/server): the description of the shapes and physics, the preview of a mesh with its boundaries as
groups (in its own process), the uploaded .msh files, and a model case validated, run and viewed through the API.

Run from the project root:  python Test/test_model_server.py
"""

import base64
import json
import os
import sys
import tempfile
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient

from femsim.server.app import create_app

BAR = {'type': 'model', 'name': 'barra', 'geometry': {'shape': 'rectangle', 'width': 2.0, 'height': 0.5, 'mesh_size': 0.25},
       'physics': {'kind': 'heat'},
       'bc': [{'boundary': 'left', 'type': 'temperature', 'value': 100.0}, {'boundary': 'right', 'type': 'temperature', 'value': 20.0}]}


def decode(text, dtype, shape=None):
    array = np.frombuffer(base64.b64decode(text), dtype=dtype)
    return array if shape is None else array.reshape(shape)


def wait(client, run_id, timeout=240.0):
    start = time.time()
    while time.time() - start < timeout:
        run = client.get(f"/api/runs/{run_id}").json()
        if run['status'] in ('done', 'failed', 'cancelled'):
            return run
        time.sleep(0.3)
    raise AssertionError("la ejecucion no termino")


def square_msh(path):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    gmsh.model.add('c')
    surface = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
    gmsh.model.occ.synchronize()
    lines = [tag for _, tag in gmsh.model.getBoundary([(2, surface)], oriented=False)]
    gmsh.model.addPhysicalGroup(1, lines[:2], name='frio')
    gmsh.model.addPhysicalGroup(1, lines[2:], name='caliente')
    gmsh.model.addPhysicalGroup(2, [surface], name='dominio')
    gmsh.option.setNumber('Mesh.MeshSizeMax', 0.25)
    gmsh.model.mesh.generate(2)
    gmsh.write(path)
    gmsh.finalize()


def test_description_of_the_builder_and_the_type():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        types = {t['name']: t for t in client.get('/api/case-types').json()}
        model = types['model']
        assert model['builder'] == 'model' and types['injection']['builder'] is None
        assert [item['name'] for item in model['lists']] == ['bc']
        bc = {f['key']: f for f in model['lists'][0]['fields']}
        assert bc['boundary']['required'] and bc['type']['required'] and bc['value']['default'] is None
        assert [s['name'] for s in model['sections']] == ['material', 'geometry', 'physics', 'study', 'output']

        builder = client.get('/api/model-builder').json()
        assert [s['name'] for s in builder['shapes']] == ['rectangle', 'rectangle_with_hole', 'annulus', 'disk']
        assert builder['geometry_defaults']['shape'] == 'rectangle' and builder['geometry_defaults']['mesh_size'] > 0
        assert {p['name'] for p in builder['physics']} == {'heat', 'flow', 'flow_heat'}
        assert os.path.isdir(os.path.join(tmp, '_uploads')) and client.get('/api/runs').json() == []       # uploads is not a run


def test_every_example_validates_and_the_model_ones_run():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        examples = {e['id']: e['case'] for e in client.get('/api/examples').json()}
        assert {'placa_con_orificio', 'canal_flujo', 'dado_fundido', 'capilar_axisimetrico', 'llenado_placa'} <= set(examples)
        for name, case in examples.items():
            assert client.post('/api/validate', json={'case': case}).status_code == 200, name
        assert examples['placa_con_orificio']['type'] == 'model' and len(examples['placa_con_orificio']['bc']) == 3


def test_library_materials_and_a_polymer_model():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        info = client.get('/api/materials/POLYFORT_FPP30GFC_K1079')
        assert info.status_code == 200
        body = info.json()
        assert body['properties'] == {'rho': 970.0, 'Cp': 2000.0, 'k': 0.22} and body['viscosity']['model'] == 'CrossWLF'
        assert body['pvt'] is True and body['kinetics'] is False and body['id'] == 'POLYFORT_FPP30GFC_K1079' and body['source']
        assert client.get('/api/materials/no_existe').status_code == 404
        assert client.get('/api/materials/..%5Cx').status_code in (404, 422)

        # a model with a library material, the inlet flow and the axisymmetric option, validated and run through the API
        pipe = {'type': 'model', 'name': 'tubo', 'geometry': {'shape': 'rectangle', 'width': 0.5, 'height': 3.0, 'mesh_size': 0.06, 'axisymmetric': True},
                'material': {'mu': 2.0}, 'physics': {'kind': 'flow'},
                'bc': [{'boundary': 'left', 'type': 'symmetry'}, {'boundary': 'bottom', 'type': 'inlet_flow', 'q': 0.1},
                       {'boundary': 'top', 'type': 'outlet'}, {'boundary': 'right', 'type': 'no_slip'}]}
        assert client.post('/api/validate', json={'case': pipe}).status_code == 200
        wrong = client.post('/api/validate', json={'case': {**pipe, 'bc': pipe['bc'][1:]}})
        assert wrong.status_code == 422 and 'symmetry' in wrong.json()['detail']
        done = wait(client, client.post('/api/runs', json={'case': pipe}).json()['id'])
        assert done['status'] == 'done', done['error']
        results = done['records'][0]['results']
        assert abs(results['pressure_drop'] / (8 * 2.0 * 3.0 * 0.1 / (3.141592653589793 * 0.5 ** 4)) - 1.0) < 0.03
        assert 'converged' not in results and 'flow_in_bottom' in results and results['material'] == 'modelo'


def test_preview_of_a_mesh_with_its_boundaries():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        response = client.post('/api/preview-mesh', json={'geometry': {'shape': 'rectangle', 'width': 2.0, 'height': 1.0, 'mesh_size': 0.25}})
        assert response.status_code == 200, response.text
        mesh = response.json()
        assert mesh['dim'] == 2 and mesh['element_type'] == 'tri3' and mesh['fields'] == []
        points = decode(mesh['points'], '<f4', (-1, 3)).astype(float)
        triangles = decode(mesh['triangles'], '<u4', (-1, 3)).astype(int)
        a, b, c = (points[triangles[:, i]] for i in range(3))
        assert abs(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2 - 2.0) < 1e-6
        assert mesh['bounds'] == [[0.0, 0.0, 0.0], [2.0, 1.0, 0.0]] and 0 < mesh['size_min'] <= mesh['size_max'] <= 0.25 * 1.5

        boundaries = {g['name']: g for g in mesh['boundaries']}
        assert sorted(boundaries) == ['bottom', 'left', 'right', 'top']
        left = decode(boundaries['left']['edges'], '<u4', (-1, 2)).astype(int)
        assert len(left) == boundaries['left']['count'] > 0 and np.all(points[left][:, :, 0] < 1e-9)
        top = decode(boundaries['top']['edges'], '<u4', (-1, 2)).astype(int)
        assert np.allclose(points[top][:, :, 1], 1.0)

        quads = client.post('/api/preview-mesh', json={'geometry': {'shape': 'disk', 'radius': 0.5, 'mesh_size': 0.1, 'elements': 'quadrilaterals'}}).json()
        assert quads['element_type'] == 'quad4' and [g['name'] for g in quads['boundaries']] == ['wall']

        # the mesh follows the size
        fine = client.post('/api/preview-mesh', json={'geometry': {'shape': 'rectangle', 'width': 2.0, 'height': 1.0, 'mesh_size': 0.1}}).json()
        assert fine['n_elements'] > 3 * mesh['n_elements']

        def message(geometry):
            answer = client.post('/api/preview-mesh', json={'geometry': geometry})
            assert answer.status_code == 422, (geometry, answer.text)
            return answer.json()['detail']

        assert 'orificio' in message({'shape': 'rectangle_with_hole', 'width': 1.0, 'height': 1.0, 'hole_radius': 0.7})
        assert "'hexagono'" in message({'shape': 'hexagono'})
        assert 'mesh_size' in message({'shape': 'rectangle', 'mesh_size': -1})
        assert 'width' in message({'shape': 'rectangle', 'width': 0})
        assert 'geometry.file' in message({'shape': 'file'})
        assert 'falta.msh' in message({'shape': 'file', 'file': 'falta.msh'})


def test_uploaded_meshes():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        path = os.path.join(tmp, 'cuadrado.msh')
        square_msh(path)
        content = open(path, 'rb').read()

        stored = client.put('/api/uploads/cuadrado.msh', content=content)
        assert stored.status_code == 201 and stored.json() == {'name': 'cuadrado.msh', 'size': len(content)}
        assert client.get('/api/uploads').json() == [{'name': 'cuadrado.msh', 'size': len(content)}]

        mesh = client.post('/api/preview-mesh', json={'geometry': {'shape': 'file', 'file': 'cuadrado.msh'}}).json()
        assert sorted(g['name'] for g in mesh['boundaries']) == ['caliente', 'frio'] and mesh['n_elements'] > 10

        assert client.put('/api/uploads/malla.stl', content=b'x').status_code == 422                       # only .msh
        assert client.put('/api/uploads/vacio.msh', content=b'').status_code == 422
        assert client.put('/api/uploads/..%5Cfuera.msh', content=b'x').status_code == 422                    # no path in the name
        assert client.put('/api/uploads/.oculto.msh', content=b'x').status_code == 422
        assert not os.path.exists(os.path.join(tmp, 'fuera.msh'))
        assert [u['name'] for u in client.get('/api/uploads').json()] == ['cuadrado.msh']

        broken = client.put('/api/uploads/roto.msh', content=b'esto no es una malla')
        assert broken.status_code == 201
        assert client.post('/api/preview-mesh', json={'geometry': {'shape': 'file', 'file': 'roto.msh'}}).status_code == 422


def test_a_model_case_through_the_api():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        valid = client.post('/api/validate', json={'case': BAR})
        assert valid.status_code == 200 and valid.json()['runs'][0]['params']['bc'][1]['value'] == 20.0

        wrong = client.post('/api/validate', json={'case': {**BAR, 'bc': [{'boundary': 'izquierda', 'type': 'temperature', 'value': 1.0}]}})
        assert wrong.status_code == 422 and "bc[0]" in wrong.json()['detail'] and 'left' in wrong.json()['detail']
        from_toml = client.post('/api/validate', json={'toml': '''type = "model"
[geometry]
shape = "rectangle"
[[bc]]
boundary = "left"
type = "temperature"
value = 1.0
'''})
        assert from_toml.status_code == 200, from_toml.text

        run = client.post('/api/runs', json={'case': BAR}).json()
        done = wait(client, run['id'])
        assert done['status'] == 'done', done['error']
        results = done['records'][0]['results']
        assert abs(results['T_max'] - 100.0) < 1e-8 and abs(results['T_min'] - 20.0) < 1e-8

        series = client.get(f"/api/runs/{run['id']}/fields").json()
        assert len(series) == 1
        mesh = client.get(f"/api/runs/{run['id']}/mesh", params={'file': series[0]['steps'][0]['file']}).json()
        assert [f['name'] for f in mesh['fields']] == ['T'] and abs(mesh['fields'][0]['max'] - 100.0) < 1e-4


def test_a_model_on_an_uploaded_mesh_runs():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        path = os.path.join(tmp, 'cuadrado.msh')
        square_msh(path)
        client.put('/api/uploads/cuadrado.msh', content=open(path, 'rb').read())
        case = {'type': 'model', 'name': 'sobre_malla', 'geometry': {'shape': 'file', 'file': 'cuadrado.msh'},
                'bc': [{'boundary': 'frio', 'type': 'temperature', 'value': 0.0}, {'boundary': 'caliente', 'type': 'temperature', 'value': 10.0}]}
        run = client.post('/api/runs', json={'case': case}).json()
        done = wait(client, run['id'])
        assert done['status'] == 'done', done['error']
        results = done['records'][0]['results']
        assert results['T_min'] >= -1e-9 and results['T_max'] <= 10.0 + 1e-9 and results['nodes'] > 10

        wrong = client.post('/api/runs', json={'case': {**case, 'bc': [{'boundary': 'nada', 'type': 'temperature', 'value': 1.0}]}})
        assert wrong.status_code == 201                      # the boundaries of a file are only known when it is read...
        failed = wait(client, wrong.json()['id'])
        assert failed['status'] == 'failed' and "'nada'" in failed['error'] and 'frio' in failed['error']     # ...and the run says it


if __name__ == "__main__":
    tests = [test_description_of_the_builder_and_the_type, test_every_example_validates_and_the_model_ones_run, test_library_materials_and_a_polymer_model,
             test_preview_of_a_mesh_with_its_boundaries, test_uploaded_meshes,
             test_a_model_case_through_the_api, test_a_model_on_an_uploaded_mesh_runs]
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
