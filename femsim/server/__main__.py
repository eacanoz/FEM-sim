"""python -m femsim.server: starts the local server of the interface."""

import argparse
import os
import sys


def main(argv=None):

    parser = argparse.ArgumentParser(prog='femsim.server', description='Servidor local de FEM-sim para la interfaz grafica.')
    parser.add_argument('--host', default='127.0.0.1', help='direccion de escucha (por defecto solo este equipo)')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--workspace', help='carpeta donde se guardan las ejecuciones (por defecto FEMSIM_WORKSPACE o ~/.femsim/runs)')
    parser.add_argument('--frontend', help='carpeta de la interfaz compilada, que el servidor sirve en / (por defecto frontend/dist si existe: '
                                           'cd frontend && npm run build)')
    parser.add_argument('--jobs', type=int, default=1, help='ejecuciones simultaneas')
    parser.add_argument('--cors', action='append', default=[], metavar='ORIGEN',
                        help='origen permitido (se puede repetir), p. ej. http://localhost:5173 para el servidor de desarrollo')
    args = parser.parse_args(argv)

    try:
        import uvicorn
        from .app import create_app
    except ImportError as error:
        print(f"femsim.server: {error}. Instale las dependencias: pip install femsim[server]", file=sys.stderr)
        return 2

    frontend = args.frontend
    if frontend is None:
        built = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'frontend', 'dist')
        frontend = built if os.path.isdir(built) else None

    app = create_app(args.workspace, frontend=frontend, max_parallel=args.jobs, origins=args.cors)
    print(f"femsim: http://{args.host}:{args.port}" + ("" if frontend else "  (sin interfaz: compile frontend con npm run build; la API esta en /api/docs)"), flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')
    return 0


if __name__ == '__main__':
    sys.exit(main())
