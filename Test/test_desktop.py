"""Desktop launcher (femsim/desktop.py): the server in a thread of the process on a free local port, the smoke test (--check), stopping it with its
runs, and, only if FEMSIM_TEST_WINDOW=1 (it opens a window for a moment), the interface inside a real native window.

Run from the project root:  python Test/test_desktop.py
"""

import json
import multiprocessing
import os
import sys
import tempfile
import time
import traceback
from urllib.error import URLError
from urllib.request import Request, urlopen

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from femsim import desktop


def fake_frontend(folder):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, 'index.html'), 'w', encoding='utf-8') as file:
        file.write('<!doctype html><html><body><div id="root"></div></body></html>')
    return folder


def get(url):
    return json.load(urlopen(url, timeout=10))


def test_free_port_and_local_only():
    port = desktop.free_port()
    assert 1024 < port < 65536
    with tempfile.TemporaryDirectory() as tmp:
        server = desktop.LocalServer(os.path.join(tmp, 'ws'), fake_frontend(os.path.join(tmp, 'web'))).start()
        try:
            assert server.host == '127.0.0.1' and server.url == f"http://127.0.0.1:{server.port}"
            assert get(f"{server.url}/api/health")['ok']
        finally:
            server.stop()
        assert not server.thread.is_alive()
        try:
            urlopen(f"{server.url}/api/health", timeout=3)
        except (URLError, ConnectionError, OSError):
            pass
        else:
            raise AssertionError("el servidor sigue respondiendo despues de parar")


def test_check_reports_the_interface():
    with tempfile.TemporaryDirectory() as tmp:
        server = desktop.LocalServer(os.path.join(tmp, 'ws'), fake_frontend(os.path.join(tmp, 'web'))).start()
        try:
            ok, lines = desktop.check(server)
        finally:
            server.stop()
        assert ok and 'interfaz: si' in lines[2] and 'injection' in lines[1] and server.url in lines[0]

        # without the built interface the check fails and says how to build it
        server = desktop.LocalServer(os.path.join(tmp, 'ws'), frontend=os.path.join(tmp, 'no_existe')).start()
        try:
            ok, lines = desktop.check(server)
        finally:
            server.stop()
        assert not ok and 'npm run build' in lines[2]


def desktop_frontend_is_built():
    from femsim.server.app import default_frontend
    return default_frontend() is not None


def test_main_check_exits_with_the_state():
    with tempfile.TemporaryDirectory() as tmp:
        code = desktop.main(['--check', '--workspace', os.path.join(tmp, 'ws'), '--frontend', fake_frontend(os.path.join(tmp, 'web'))])
        assert code == 0


def test_selftest_solves_a_case_and_a_model():
    with tempfile.TemporaryDirectory() as tmp:
        code = desktop.main(['--selftest', '--workspace', os.path.join(tmp, 'ws'), '--frontend', fake_frontend(os.path.join(tmp, 'web'))])
        assert code == 0


def test_stopping_cancels_the_runs_in_progress():
    with tempfile.TemporaryDirectory() as tmp:
        workspace = os.path.join(tmp, 'ws')
        server = desktop.LocalServer(workspace, fake_frontend(os.path.join(tmp, 'web'))).start()
        try:
            case = {'type': 'injection', 'name': 'lento', 'material': {'file': 'POLYFORT_FPP30GFC_K1079'},
                    'geometry': {'element_size': 5e-4}, 'process': {'fill_time': 0.5}}
            request = Request(f"{server.url}/api/runs", data=json.dumps({'case': case}).encode(), headers={'Content-Type': 'application/json'})
            run = json.load(urlopen(request, timeout=30))

            start = time.time()
            while not server.running_runs() and time.time() - start < 30:
                time.sleep(0.1)
            assert [r.id for r in server.running_runs()] == [run['id']]
            while get(f"{server.url}/api/runs/{run['id']}")['status'] != 'running' and time.time() - start < 60:
                time.sleep(0.2)
        finally:
            server.stop()

        info = json.load(open(os.path.join(workspace, run['id'], '.run.json'), encoding='utf-8'))
        assert info['status'] == 'cancelled', info['status']
        assert not server.running_runs()


def test_the_interface_in_a_native_window():
    if os.environ.get('FEMSIM_TEST_WINDOW') != '1':
        print("      (omitida: FEMSIM_TEST_WINDOW=1 abre una ventana)")
        return
    import webview

    built = desktop_frontend_is_built()
    assert built, "compile la interfaz: cd frontend && npm run build"
    with tempfile.TemporaryDirectory() as tmp:
        server = desktop.LocalServer(os.path.join(tmp, 'ws')).start()
        window = webview.create_window('prueba', server.url, width=1100, height=750)
        seen = {}

        def probe():
            for _ in range(100):
                time.sleep(0.3)
                try:
                    if window.evaluate_js("document.querySelector('h1') && document.querySelector('h1').textContent") == 'FEM-sim':
                        break
                except Exception:
                    pass
            seen['h1'] = window.evaluate_js("document.querySelector('h1').textContent")
            seen['webgl2'] = window.evaluate_js("!!document.createElement('canvas').getContext('webgl2')")
            window.destroy()

        try:
            webview.start(probe)
        finally:
            server.stop()
        assert seen == {'h1': 'FEM-sim', 'webgl2': True}, seen


if __name__ == "__main__":
    multiprocessing.freeze_support()
    tests = [test_free_port_and_local_only, test_check_reports_the_interface, test_main_check_exits_with_the_state,
             test_selftest_solves_a_case_and_a_model, test_stopping_cancels_the_runs_in_progress, test_the_interface_in_a_native_window]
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
