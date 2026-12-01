"""python -m femsim.server: starts the local server of the interface."""

import argparse
import sys


def main(argv=None):

    parser = argparse.ArgumentParser(prog='femsim.server', description='Servidor local de FEM-sim para la interfaz grafica.')
    parser.add_argument('--host', default='127.0.0.1', help='direccion de escucha (por defecto solo este equipo)')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--workspace', help='carpeta donde se guardan las ejecuciones (por defecto FEMSIM_WORKSPACE o ~/.femsim/runs)')
    parser.add_argument('--frontend', help='carpeta de la interfaz compilada, que el servidor sirve en /')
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

    app = create_app(args.workspace, frontend=args.frontend, max_parallel=args.jobs, origins=args.cors)
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')
    return 0


if __name__ == '__main__':
    sys.exit(main())
