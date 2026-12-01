"""HTTP API of femsim for the graphical interface (web, or the desktop shell around it).

    python -m femsim.server [--host 127.0.0.1] [--port 8765] [--workspace DIR] [--frontend DIR]

Endpoints (JSON unless said; every one under /api):

    GET    /health                      version and workspace
    GET    /case-types                  the types of case with their sections and keys (femsim/server/schema.py)
    GET    /materials, /materials/{name}   names of the material library; one material: properties and viscosity law
    GET    /examples                    the case files of examples/casos as dictionaries
    GET    /model-builder               the shapes and physics of the model builder (Source/ModelBuilder.py describe()) and the geometry defaults
    POST   /preview-mesh                {geometry} -> the mesh of the geometry (own process) with its boundaries as groups, or 422
    GET    /uploads, PUT /uploads/{name}   the .msh files of the user (shape = 'file'), kept in <workspace>/_uploads
    POST   /parse-toml                 {toml} -> the case as a dictionary (to load a TOML file into the form), or 422
    POST   /validate                    {case | toml, overrides} -> the runs it would do (a sweep expands), or 422 naming the key
    POST   /runs                        {case | toml, overrides} -> 201 with the run; it solves in its own process
    GET    /runs                        every run, newest first
    GET    /runs/{id}                   state, case and, when done, the records of the results
    GET    /runs/{id}/events            server-sent events: log lines, status changes, result/error (Last-Event-ID resumes)
    POST   /runs/{id}/cancel            stops it
    DELETE /runs/{id}                   deletes the run and its files (it must have ended)
    GET    /runs/{id}/fields            the .vtu / .pvd results of the run as series of steps [{id, title, steps: [{file, time}]}]
    GET    /runs/{id}/mesh?file=&geometry=   one .vtu for the viewer: surface triangles, outline and nodal fields (femsim/server/meshview.py)
    GET    /runs/{id}/files             files written by the run
    GET    /runs/{id}/files/{path}      one file

The server holds no state beyond the workspace folder (see runs.py), so it can restart and the runs are still there. It listens on
127.0.0.1 by default: it runs whatever case it is given, so do not expose it to a network without adding authentication first.
"""

import asyncio
import json
import os
import tomllib
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from Source import Cases

from . import meshview, preview, schema
from .runs import FINAL, RunManager


class CaseRequest(BaseModel):

    case: Optional[dict[str, Any]] = None          # the case as a dictionary (what a TOML file holds)...
    toml: Optional[str] = None                     # ...or the text of the TOML file
    overrides: list[str] = []                      # 'section.key=value', as --set


class TomlRequest(BaseModel):

    toml: str


class GeometryRequest(BaseModel):

    geometry: dict[str, Any]                       # the [geometry] section of a model case (the keys that differ from the defaults)

MAX_UPLOAD = 50 * 1048576                          # bytes of an uploaded mesh


def _checked(request):

    """(case dictionary, runs the case expands to) or HTTP 422 with the message of Cases (it names the file and the key)."""

    if (request.case is None) == (request.toml is None):
        raise HTTPException(422, "Indique 'case' o 'toml' (uno de los dos).")

    try:
        data = request.case if request.case is not None else tomllib.loads(request.toml)
    except tomllib.TOMLDecodeError as error:
        raise HTTPException(422, f"TOML invalido ({error}).") from None

    try:
        runs = Cases.run_case(data, overrides=request.overrides, dry_run=True)
        from Source.Material import material
        for run in runs:
            name = run['params'].get('material', {}).get('file')
            if name:
                material._find(name)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(422, str(error)) from None

    # the dictionary that is stored is the one with the overrides already applied: the run does not apply them twice
    data = dict(data)
    for assignment in request.overrides:
        Cases.apply_override(data, assignment)

    return data, runs


def default_frontend():

    """The built interface (frontend/dist) next to the package, in the repository or inside the bundle of the desktop app; None if absent."""

    built = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'frontend', 'dist')
    return built if os.path.isdir(built) else None


def create_app(workspace=None, frontend=None, max_parallel=1, origins=()):

    manager = RunManager(workspace, max_parallel=max_parallel)

    @asynccontextmanager
    async def lifespan(_):
        yield
        manager.shutdown()                                        # the runs still going are stopped with the server

    app = FastAPI(title='femsim', description='Servidor local de FEM-sim', docs_url='/api/docs', openapi_url='/api/openapi.json',
                  lifespan=lifespan)
    app.state.manager = manager

    if origins:                                                   # a frontend served elsewhere (the Vite server of development)
        app.add_middleware(CORSMiddleware, allow_origins=list(origins), allow_methods=['*'], allow_headers=['*'])

    def find(run_id):
        run = manager.get(run_id)
        if run is None:
            raise HTTPException(404, f"No existe la ejecucion {run_id!r}.")
        return run

    @app.get('/api/health')
    def health():
        import femsim
        return {'ok': True, 'version': femsim.__version__, 'workspace': manager.workspace}

    @app.get('/api/case-types')
    def case_types():
        return schema.case_types_schema()

    @app.get('/api/materials')
    def materials():
        return schema.materials()

    @app.get('/api/materials/{name}')
    def material_detail(name: str):
        try:
            return schema.material_info(name)
        except KeyError:
            raise HTTPException(404, f"No existe el material {name!r} en la biblioteca.") from None

    @app.get('/api/examples')
    def examples():
        return schema.examples()

    @app.get('/api/model-builder')
    def model_builder():
        from Source import ModelBuilder
        return {**ModelBuilder.describe(), 'geometry_defaults': ModelBuilder.geometry_defaults()}

    @app.post('/api/preview-mesh')
    def preview_mesh(request: GeometryRequest):
        from Source import ModelBuilder
        geometry = {**ModelBuilder.geometry_defaults(), **request.geometry}
        try:
            ModelBuilder.check_geometry(geometry)                          # quick checks before starting a process
            return preview.preview(geometry, manager.uploads)
        except (ValueError, preview.PreviewError) as error:
            raise HTTPException(422, str(error)) from None

    @app.get('/api/uploads')
    def list_uploads():
        return [{'name': name, 'size': os.path.getsize(os.path.join(manager.uploads, name))}
                for name in sorted(os.listdir(manager.uploads)) if name.lower().endswith('.msh')]

    @app.put('/api/uploads/{name}', status_code=201)
    async def upload(name: str, request: Request):
        safe = os.path.basename(name)
        if safe != name or not safe.lower().endswith('.msh') or safe.startswith('.'):
            raise HTTPException(422, "Solo se admiten archivos .msh (malla de gmsh con grupos físicos); el nombre no puede llevar ruta.")
        body = await request.body()
        if not body or len(body) > MAX_UPLOAD:
            raise HTTPException(413 if body else 422, f"El archivo está vacío o pesa más de {MAX_UPLOAD // 1048576} MB.")
        with open(os.path.join(manager.uploads, safe), 'wb') as file:
            file.write(body)
        return {'name': safe, 'size': len(body)}

    @app.post('/api/parse-toml')
    def parse_toml(request: TomlRequest):
        try:
            return tomllib.loads(request.toml)
        except tomllib.TOMLDecodeError as error:
            raise HTTPException(422, f"TOML invalido ({error}).") from None

    @app.post('/api/validate')
    def validate(request: CaseRequest):
        data, runs = _checked(request)
        return {'valid': True, 'type': data['type'], 'name': runs[0]['name'], 'runs': [{'sweep': r['sweep'], 'params': r['params']} for r in runs]}

    @app.post('/api/runs', status_code=201)
    def create_run(request: CaseRequest):
        data, runs = _checked(request)
        run = manager.start(data, name=runs[0]['name'], case_type=data['type'], runs=len(runs))
        return run.detail()

    @app.get('/api/runs')
    def list_runs():
        return manager.list()

    @app.get('/api/runs/{run_id}')
    def get_run(run_id: str):
        return find(run_id).detail()

    @app.get('/api/runs/{run_id}/events')
    async def run_events(run_id: str, request: Request):

        run = find(run_id)
        last = request.headers.get('last-event-id')
        index = int(last) + 1 if last and last.isdigit() else 0

        async def stream():
            nonlocal index
            while True:
                while index < len(run.events):
                    event = run.events[index]
                    yield f"id: {index}\nevent: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                    index += 1
                if run.status in FINAL and index >= len(run.events):
                    return
                if await request.is_disconnected():
                    return
                await asyncio.sleep(0.2)

        return StreamingResponse(stream(), media_type='text/event-stream',
                                 headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

    @app.post('/api/runs/{run_id}/cancel')
    def cancel_run(run_id: str):
        find(run_id)
        return manager.cancel(run_id).detail()

    @app.delete('/api/runs/{run_id}', status_code=204)
    def delete_run(run_id: str):
        find(run_id)
        try:
            manager.delete(run_id)
        except ValueError as error:
            raise HTTPException(409, str(error)) from None

    @app.get('/api/runs/{run_id}/files')
    def run_files(run_id: str):
        return find(run_id).files()

    @app.get('/api/runs/{run_id}/fields')
    def run_fields(run_id: str):
        run = find(run_id)
        return meshview.field_series(run.directory, [f['path'] for f in run.files()])

    @app.get('/api/runs/{run_id}/mesh')
    def run_mesh(run_id: str, file: str, geometry: bool = True):
        full = find(run_id).file_path(file)
        if full is None or not file.lower().endswith('.vtu'):
            raise HTTPException(404, f"No existe el archivo .vtu {file!r} en la ejecucion.")
        try:
            return meshview.mesh_json(full, geometry=geometry)
        except meshview.VtuError as error:
            raise HTTPException(422, f"{file}: {error}") from None

    @app.get('/api/runs/{run_id}/files/{path:path}')
    def run_file(run_id: str, path: str):
        full = find(run_id).file_path(path)
        if full is None:
            raise HTTPException(404, f"No existe el archivo {path!r} en la ejecucion.")
        return FileResponse(full)

    if frontend and os.path.isdir(frontend):                      # the built interface, served by the same process (desktop shell)
        app.mount('/', StaticFiles(directory=frontend, html=True), name='frontend')

    return app
