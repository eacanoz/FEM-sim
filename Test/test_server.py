"""Local server of the graphical interface (femsim/server): the description of the cases for the forms, the checks of a case before running
it, a run in its own process with its events and files, cancelling, deleting, restarting on the same workspace and the safety of the file
route.

Run from the project root:  python Test/test_server.py      (needs fastapi, uvicorn and httpx: pip install femsim[server])
"""

import json
import os
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient

from femsim.server.app import create_app

SLIT = {'type': 'slit_die', 'name': 'demo', 'material': {'file': 'POLYFORT_FPP30GFC_K1079'},
        'geometry': {'nx': 20, 'ny': 6}, 'process': {'flow_rate': 5.0e-5}}


def wait(client, run_id, final=('done', 'failed', 'cancelled'), timeout=180.0):
    start = time.time()
    while time.time() - start < timeout:
        run = client.get(f"/api/runs/{run_id}").json()
        if run['status'] in final:
            return run
        time.sleep(0.3)
    raise AssertionError(f"la ejecucion {run_id} no termino: {run['status']}")


def events(client, run_id):
    """Events of the stream of a run that has ended."""
    found = []
    with client.stream('GET', f"/api/runs/{run_id}/events") as response:
        assert response.headers['content-type'].startswith('text/event-stream')
        for line in response.iter_lines():
            if line.startswith('data: '):
                found.append(json.loads(line[6:]))
    return found


def test_schema_describes_the_cases():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        health = client.get('/api/health').json()
        assert health['ok'] and health['workspace'] == os.path.abspath(tmp)

        types = {t['name']: t for t in client.get('/api/case-types').json()}
        assert {'slit_die', 'capillary_rheometer', 'injection'} <= set(types)

        injection = types['injection']
        assert injection['title'] and 'Hele-Shaw' in injection['doc']
        fields = {(s['name'], f['key']): f for s in injection['sections'] for f in s['fields']}
        assert fields['process', 'fill_time']['required'] and fields['process', 'fill_time']['default'] is None
        assert fields['process', 'T_melt'] == {'key': 'T_melt', 'required': False, 'default': 230.0, 'type': 'number'}
        assert fields['process', 'thermal']['type'] == 'boolean' and fields['geometry', 'length']['type'] == 'number'
        assert fields['material', 'file']['widget'] == 'material' and fields['material', 'file']['required']
        assert fields['output', 'directory']['widget'] == 'hidden'
        assert fields['material', 'rho']['type'] == 'any' and fields['material', 'rho']['default'] is None
        rheometer = {(s['name'], f['key']): f for s in types['capillary_rheometer']['sections'] for f in s['fields']}
        assert rheometer['process', 'shear_rates']['type'] == 'list' and rheometer['process', 'shear_rates']['item_type'] == 'number'
        json.dumps(types)                                              # everything is JSON

        assert 'POLYFORT_FPP30GFC_K1079' in client.get('/api/materials').json()
        examples = {e['id']: e['case'] for e in client.get('/api/examples').json()}
        assert examples['llenado_placa']['type'] == 'injection' and examples['llenado_placa']['sweep']['fill_time']
        assert client.post('/api/validate', json={'case': examples['llenado_placa']}).status_code == 200


def test_validation_names_the_key():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        ok = client.post('/api/validate', json={'case': SLIT, 'overrides': ['process.flow_rate=2e-5']})
        assert ok.status_code == 200 and ok.json()['runs'][0]['params']['process']['flow_rate'] == 2e-5

        swept = client.post('/api/validate', json={'case': {**SLIT, 'sweep': {'flow_rate': [1e-5, 2e-5, 4e-5]}}}).json()
        assert len(swept['runs']) == 3 and swept['runs'][2]['sweep'] == {'flow_rate': 4e-5}

        text = 'type = "slit_die"\n[material]\nfile = "POLYFORT_FPP30GFC_K1079"\n[process]\nflow_rate = 1e-4\n'
        assert client.post('/api/validate', json={'toml': text}).status_code == 200

        def message(body):
            response = client.post('/api/validate', json=body)
            assert response.status_code == 422, (body, response.text)
            return response.json()['detail']

        assert 'process.flow_rate' in message({'case': {'type': 'slit_die', 'material': {'file': 'POLYFORT_FPP30GFC_K1079'}}})
        assert 'geometry.altura' in message({'case': {**SLIT, 'geometry': {'altura': 1.0}}})
        assert 'magia' in message({'case': {'type': 'magia'}})
        assert 'TOML' in message({'toml': 'type = '})
        assert 'material_que_no_existe' in message({'case': {**SLIT, 'material': {'file': 'material_que_no_existe'}}})
        assert 'uno de los dos' in message({})
        assert 'uno de los dos' in message({'case': SLIT, 'toml': text})

        parsed = client.post('/api/parse-toml', json={'toml': text})
        assert parsed.status_code == 200 and parsed.json() == {'type': 'slit_die', 'material': {'file': 'POLYFORT_FPP30GFC_K1079'},
                                                               'process': {'flow_rate': 1e-4}}
        assert client.post('/api/parse-toml', json={'toml': 'type = '}).status_code == 422
        assert client.get('/api/runs').json() == []                       # validating starts nothing


def test_run_end_to_end():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        created = client.post('/api/runs', json={'case': SLIT, 'overrides': ['process.flow_rate=3e-5', 'name="corrida"']})
        assert created.status_code == 201
        run = created.json()
        assert run['name'] == 'corrida' and run['type'] == 'slit_die' and run['case']['process']['flow_rate'] == 3e-5

        done = wait(client, run['id'])
        assert done['status'] == 'done', done
        record = done['records'][0]
        assert record['run'] == 'corrida' and record['results']['converged'] and record['results']['pressure_drop'] > 0
        assert done['started'] >= done['created'] and done['finished'] >= done['started'] and done['error'] is None

        stream = events(client, run['id'])
        assert [e['status'] for e in stream if e['type'] == 'status'] == ['queued', 'running', 'done']
        assert any(e['type'] == 'log' for e in stream), "el log del solver debe llegar como eventos"
        assert stream[-2]['type'] == 'result' and stream[-1]['type'] == 'status'

        # the stream resumes after the last event the client saw
        with client.stream('GET', f"/api/runs/{run['id']}/events", headers={'Last-Event-ID': str(len(stream) - 2)}) as response:
            resumed = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith('data: ')]
        assert resumed == [stream[-1]]

        files = {f['path']: f['size'] for f in client.get(f"/api/runs/{run['id']}/files").json()}
        assert 'corrida_results.json' in files and not any(name.startswith('.') for name in files)
        saved = client.get(f"/api/runs/{run['id']}/files/corrida_results.json")
        assert saved.status_code == 200 and saved.json()['results']['pressure_drop'] == record['results']['pressure_drop']

        assert [r['id'] for r in client.get('/api/runs').json()] == [run['id']]
        assert client.delete(f"/api/runs/{run['id']}").status_code == 204
        assert client.get(f"/api/runs/{run['id']}").status_code == 404
        assert not os.path.exists(os.path.join(tmp, run['id']))


def test_a_failing_run_reports_its_error():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        # valid for the checks, impossible to solve: a mesh with a single element along the aperture
        case = {**SLIT, 'geometry': {'nx': 1, 'ny': 0}}
        run = client.post('/api/runs', json={'case': case}).json()
        done = wait(client, run['id'])
        assert done['status'] == 'failed' and done['error'], done
        assert any(e['type'] == 'error' for e in events(client, run['id']))


def test_cancel_delete_and_restart():
    with tempfile.TemporaryDirectory() as tmp:
        with TestClient(create_app(tmp)) as client:
            slow = {'type': 'injection', 'name': 'lento', 'material': {'file': 'POLYFORT_FPP30GFC_K1079'},
                    'geometry': {'element_size': 5e-4}, 'process': {'fill_time': 0.5}}
            run = client.post('/api/runs', json={'case': slow}).json()
            assert client.delete(f"/api/runs/{run['id']}").status_code == 409          # not finished

            wait(client, run['id'], final=('running',))
            cancelled = client.post(f"/api/runs/{run['id']}/cancel").json()
            assert cancelled['status'] == 'cancelled'
            time.sleep(0.5)
            assert client.get(f"/api/runs/{run['id']}").json()['status'] == 'cancelled'   # the supervisor does not overwrite it
            assert client.post(f"/api/runs/{run['id']}/cancel").json()['status'] == 'cancelled'

            # a run that was in progress when the server stopped is 'interrupted' for the next one
            info_path = os.path.join(tmp, run['id'], '.run.json')
            info = json.load(open(info_path, encoding='utf-8'))
            info['status'] = 'running'
            json.dump(info, open(info_path, 'w', encoding='utf-8'))

            finished = client.post('/api/runs', json={'case': SLIT}).json()
            assert wait(client, finished['id'])['status'] == 'done'

        with TestClient(create_app(tmp)) as client:                                  # another server on the same workspace
            runs = {r['id']: r for r in client.get('/api/runs').json()}
            assert runs[run['id']]['status'] == 'interrupted' and 'servidor' in runs[run['id']]['error']
            assert runs[finished['id']]['status'] == 'done'
            assert client.get(f"/api/runs/{finished['id']}").json()['records'][0]['results']['converged']
            assert any(e['type'] == 'log' for e in events(client, finished['id']))   # the events were kept


def test_files_stay_inside_the_run():
    with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(tmp)) as client:
        secret = os.path.join(tmp, 'secreto.txt')
        open(secret, 'w').write('no')
        run = client.post('/api/runs', json={'case': SLIT}).json()
        wait(client, run['id'])

        for path in ('../secreto.txt', '..%2Fsecreto.txt', '.run.json', '.events.jsonl', 'no_existe.txt', '../../secreto.txt'):
            assert client.get(f"/api/runs/{run['id']}/files/{path}").status_code == 404, path
        assert client.get('/api/runs/inexistente/files').status_code == 404
        assert client.get('/api/runs/inexistente/events').status_code == 404


if __name__ == "__main__":
    tests = [test_schema_describes_the_cases, test_validation_names_the_key, test_run_end_to_end, test_a_failing_run_reports_its_error,
             test_cancel_delete_and_restart, test_files_stay_inside_the_run]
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
