"""Desktop application of femsim: the same interface as the web, in a native window, with the server inside the process.

    python -m femsim.desktop                    # opens the window (pip install femsim[desktop]; Windows needs the WebView2 runtime)
    python -m femsim.desktop --workspace DIR    # where the runs are kept (default FEMSIM_WORKSPACE or ~/.femsim/runs)
    python -m femsim.desktop --check            # starts the server, asks it for its state and leaves: a smoke test, also of the packaged app
    python -m femsim.desktop --selftest         # the same, previews a mesh and solves a small case and a small model in their own processes
    python -m femsim.desktop --browser          # no window: serves and opens the default browser (the desktop app without pywebview)

The server listens only on 127.0.0.1 on a free port. Closing the window stops it, and with it any run still going (it asks first). The runs
live in the workspace folder, so they are there when the application starts again. Packaging as a single folder with an executable:
packaging/femsim.spec (see docs/PLAN_GUI.md).
"""

import argparse
import multiprocessing
import socket
import sys
import threading
import time

TITLE = 'FEM-sim'


def free_port(host='127.0.0.1'):

    with socket.socket() as probe:
        probe.bind((host, 0))
        return probe.getsockname()[1]


class LocalServer:

    """The server of femsim/server in a thread of this process (uvicorn), on 127.0.0.1 and a free port."""

    def __init__(self, workspace=None, frontend=None, port=None, jobs=1):

        import uvicorn
        from .server.app import create_app, default_frontend

        self.host = '127.0.0.1'
        self.port = port or free_port(self.host)
        self.app = create_app(workspace, frontend=frontend or default_frontend(), max_parallel=jobs)
        self.server = uvicorn.Server(uvicorn.Config(self.app, host=self.host, port=self.port, log_level='warning'))
        self.thread = threading.Thread(target=self.server.run, name='femsim-server', daemon=True)

    @property
    def url(self):
        return f"http://{self.host}:{self.port}"

    def start(self, timeout=60.0):

        self.thread.start()
        start = time.time()
        while not self.server.started:
            if not self.thread.is_alive():
                raise RuntimeError("El servidor no pudo arrancar (puerto ocupado o falta una dependencia).")
            if time.time() - start > timeout:
                raise RuntimeError("El servidor tardo demasiado en arrancar.")
            time.sleep(0.05)
        return self

    def running_runs(self):

        return [run for run in self.app.state.manager.runs.values() if run.status in ('queued', 'running')]

    def stop(self, timeout=15.0):

        self.server.should_exit = True                  # the lifespan of the app stops the runs that are still going
        self.thread.join(timeout)


def check(server):

    """Smoke test: the server answers, serves the interface and the types of case. Returns the lines to print."""

    import json
    from urllib.error import HTTPError
    from urllib.request import urlopen

    health = json.load(urlopen(f"{server.url}/api/health", timeout=10))
    types = json.load(urlopen(f"{server.url}/api/case-types", timeout=10))
    try:
        page = urlopen(f"{server.url}/", timeout=10).read().decode('utf-8', 'replace')
    except HTTPError:                                  # 404: the server has no interface to serve
        page = ''
    has_page = 'id="root"' in page
    ok = bool(health.get('ok')) and len(types) > 0 and has_page
    interface = 'si' if has_page else 'NO (falta frontend/dist: cd frontend && npm run build)'

    return ok, [f"femsim {health['version']} en {server.url}", f"tipos de caso: {', '.join(t['name'] for t in types)}",
                f"interfaz: {interface}", f"carpeta de ejecuciones: {health['workspace']}"]


SELFTEST_CASES = [
    {'type': 'slit_die', 'name': 'autoprueba', 'material': {'file': 'POLYFORT_FPP30GFC_K1079'}, 'geometry': {'nx': 20, 'ny': 6},
     'process': {'flow_rate': 5.0e-5}},
    # a model: gmsh meshes the shape, the solver gets the boundary conditions (what the model builder needs the package to carry)
    {'type': 'model', 'name': 'autoprueba_modelo', 'geometry': {'shape': 'rectangle', 'width': 2.0, 'height': 0.5, 'mesh_size': 0.25},
     'bc': [{'boundary': 'left', 'type': 'temperature', 'value': 100.0}, {'boundary': 'right', 'type': 'temperature', 'value': 20.0}]},
    # a melt: a library material (its data and viscosity law), flow and heat coupled, the inlet with a flow rate
    {'type': 'model', 'name': 'autoprueba_polimero',
     'geometry': {'shape': 'rectangle', 'width': 20.0e-3, 'height': 1.0e-3, 'mesh_size': 4.0e-4, 'elements': 'quadrilaterals'},
     'material': {'file': 'POLYFORT_FPP30GFC_K1079'}, 'physics': {'kind': 'flow_heat', 'initial': 230.0},
     'bc': [{'boundary': 'left', 'type': 'inlet_flow', 'q': 1.0e-4}, {'boundary': 'left', 'type': 'temperature', 'value': 230.0},
            {'boundary': 'bottom', 'type': 'symmetry'}, {'boundary': 'top', 'type': 'no_slip'},
            {'boundary': 'top', 'type': 'temperature', 'value': 230.0}, {'boundary': 'right', 'type': 'outlet', 'p': 0.0}]},
]


def selftest(server, timeout=300.0):

    """End to end, as the packaged application has to be able to do: the preview of a mesh (gmsh in its own process), a small slit die case
    a small model and a small melt flow with a library material through the API (own process, JAX, the linear solver). Returns (ok, lines)."""

    import json
    from urllib.request import Request, urlopen

    def post(path, body):
        request = Request(f"{server.url}{path}", data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        return json.load(urlopen(request, timeout=120))

    lines, ok = [], True

    mesh = post('/api/preview-mesh', {'geometry': {'shape': 'rectangle', 'mesh_size': 0.25}})
    lines.append(f"malla (gmsh): {mesh['n_elements']} elementos, bordes {', '.join(b['name'] for b in mesh['boundaries'])}")
    ok = ok and mesh['n_elements'] > 0 and len(mesh['boundaries']) == 4

    for case in SELFTEST_CASES:
        run = post('/api/runs', {'case': case})
        start = time.time()
        while True:
            detail = json.load(urlopen(f"{server.url}/api/runs/{run['id']}", timeout=30))
            if detail['status'] in ('done', 'failed', 'cancelled', 'interrupted') or time.time() - start > timeout:
                break
            time.sleep(0.5)

        events = [json.loads(line[len('data: '):]) for line in urlopen(f"{server.url}/api/runs/{run['id']}/events", timeout=30).read().decode('utf-8').splitlines()
                  if line.startswith('data: ')]
        solver = next((e['text'] for e in events if e.get('text') and 'Solver:' in e['text']), 'solver no identificado')
        lines.append(f"{case['name']}: {detail['status']} en {time.time() - start:.1f} s ({solver.replace('[INFO] ', '')})")

        if detail['status'] != 'done':
            lines.append(detail.get('error') or 'sin resultado')
            return False, lines

        results = detail['records'][0]['results']
        if case['name'] == 'autoprueba_polimero':
            lines.append(f"caida de presion {results['pressure_drop']:.6g} Pa, T_max {results['T_max']:.4f} C, convergido: {results['converged']}")
            ok = ok and bool(results['converged']) and 1.0e6 < results['pressure_drop'] < 1.6e6 and results['T_max'] > 230.5
        elif case['type'] == 'model':
            lines.append(f"T entre {results['T_min']:.6g} y {results['T_max']:.6g}")
            ok = ok and abs(results['T_min'] - 20.0) < 1e-6 and abs(results['T_max'] - 100.0) < 1e-6
        else:
            lines.append(f"caida de presion {results['pressure_drop']:.6g} Pa, convergido: {results['converged']}")
            ok = ok and bool(results['converged'])

    return ok, lines


def main(argv=None):

    parser = argparse.ArgumentParser(prog='femsim.desktop', description='FEM-sim: aplicacion de escritorio.')
    parser.add_argument('--workspace', help='carpeta de las ejecuciones (por defecto FEMSIM_WORKSPACE o ~/.femsim/runs)')
    parser.add_argument('--frontend', help='carpeta de la interfaz compilada (por defecto frontend/dist)')
    parser.add_argument('--port', type=int, help='puerto local (por defecto uno libre)')
    parser.add_argument('--jobs', type=int, default=1, help='ejecuciones simultaneas')
    parser.add_argument('--check', action='store_true', help='arranca el servidor, lo comprueba y sale')
    parser.add_argument('--selftest', action='store_true', help='como --check y ademas malla una geometria y resuelve un caso y un modelo pequenos (gmsh, procesos, JAX y solver)')
    parser.add_argument('--browser', action='store_true', help='sin ventana propia: abre el navegador predeterminado')
    parser.add_argument('--debug', action='store_true', help='herramientas de desarrollo en la ventana')
    args = parser.parse_args(argv)

    try:
        server = LocalServer(args.workspace, args.frontend, args.port, args.jobs).start()
    except (ImportError, RuntimeError) as error:
        print(f"femsim.desktop: {error}", file=sys.stderr)
        return 2

    try:
        if args.check or args.selftest:
            ok, lines = check(server)
            if ok and args.selftest:
                ok, more = selftest(server)
                lines += more
            print('\n'.join(lines), flush=True)
            return 0 if ok else 1

        if args.browser:
            import webbrowser
            print(f"femsim: {server.url}  (Ctrl+C para salir)", flush=True)
            webbrowser.open(server.url)
            while True:
                time.sleep(3600)

        try:
            import webview
        except ImportError:
            print("femsim.desktop: falta pywebview (pip install femsim[desktop]); use --browser para abrirlo en el navegador.", file=sys.stderr)
            return 2

        webview.settings['ALLOW_DOWNLOADS'] = True      # "Descargar TOML", "Guardar PNG"
        window = webview.create_window(TITLE, server.url, width=1360, height=860, min_size=(900, 600))

        def closing():
            busy = server.running_runs()
            if busy and not window.create_confirmation_dialog(TITLE, f"Hay {len(busy)} ejecucion(es) en curso; cerrar la aplicacion las cancelara. ¿Cerrar?"):
                return False

        window.events.closing += closing
        webview.start(debug=args.debug)
        return 0

    except KeyboardInterrupt:
        return 0
    finally:
        server.stop()


if __name__ == '__main__':
    multiprocessing.freeze_support()                    # in the packaged app, the processes of the runs start through here
    sys.exit(main())
