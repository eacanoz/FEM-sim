# Plan de la interfaz gráfica (web y escritorio)

Una sola interfaz web sobre un servidor Python local; la app de escritorio es esa misma web en una ventana nativa.

```
Frontend web ──HTTP/SSE──► femsim/server (FastAPI) ──► Source/Cases.py ──► solvers
   └─ envuelto en pywebview/Tauri = escritorio
```

## Decisiones

- **Contrato = `Source/Cases.py`.** El servidor no conoce las físicas: describe y ejecuta *tipos de caso* (`@case_type`). Añadir un tipo de caso en `Cases.py` lo hace aparecer en la interfaz sin tocar el servidor (el formulario sale de `defaults`, ver `femsim/server/schema.py`).
- **Un proceso por ejecución** (`spawn`, no `fork`: JAX y PARDISO no sobreviven a un fork). Cancelar es `terminate()`. Lo que el solver imprime o registra llega como eventos.
- **Todo en disco** (`<workspace>/<id>/.run.json`, `.events.jsonl` y los archivos del caso). El servidor no guarda más estado, así que se puede reiniciar o sustituir; una ejecución en curso al parar queda `interrupted`.
- **Local primero, alojado después.** Escucha en 127.0.0.1. Ejecuta cualquier caso que reciba (incluida una ruta de material arbitraria): antes de exponerlo a una red hacen falta autenticación, cuotas y una lista cerrada de materiales.

## Estado

| Fase | Contenido | Estado |
|---|---|---|
| 1 | API: `femsim/server/` (`schema.py`, `runs.py`, `worker.py`, `app.py`), `python -m femsim.server`, `Test/test_server.py` | hecha (2026-11-30) |
| 2 | Frontend mínimo (React + TypeScript + Vite): formulario desde el esquema, ejecutar, log en vivo, resultados y barridos | pendiente |
| 3 | Visor de campos 2D/3D (VTU → vtk.js o three.js), selector de campo y de paso | pendiente |
| 4 | Escritorio: `pywebview` primero (servidor + ventana, empaquetado con PyInstaller); Tauri si hace falta pulir | pendiente |
| 5 | Constructor de modelos: geometría y malla (gmsh), físicas y condiciones de contorno | pendiente |

## API (fase 1)

Ver la cabecera de `femsim/server/app.py`. Resumen: `GET /api/case-types`, `/materials`, `/examples`; `POST /api/validate` (422 con el mensaje de `Cases`, que nombra la clave); `POST /api/runs`; `GET /api/runs/{id}/events` (SSE, reanuda con `Last-Event-ID`); `POST /api/runs/{id}/cancel`; `DELETE /api/runs/{id}`; `GET /api/runs/{id}/files[/ruta]`. Documentación interactiva en `/api/docs` con el servidor en marcha.

## Cosas a tener en cuenta

- Los resultados de un caso pueden contener rutas absolutas (`results['plot']`, `results['vtk']`): la interfaz debe usar la lista de `/files`, no esas rutas.
- Solo hay tres tipos de caso (`slit_die`, `capillary_rheometer`, `injection`). El alcance de la GUI es el de los tipos registrados: el cuello de botella real es declarar más físicas como casos (calor, flujo, multifase, soplado).
- La dependencia `femsim[server]` no es obligatoria para el resto del paquete.
- `max_parallel` (`--jobs`) limita ejecuciones simultáneas: cada una puede usar mucha CPU y memoria (PARDISO, JAX).
