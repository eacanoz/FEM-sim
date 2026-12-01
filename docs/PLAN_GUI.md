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
| 2 | Frontend mínimo (React + TypeScript + Vite, `frontend/`): formulario desde el esquema, ejecutar, log en vivo, resultados y barridos | hecha (2026-11-30) |
| 3 | Visor de campos 2D/3D (VTU → three.js), selector de campo, rango y mapa de color, pasos de tiempo | hecha (2026-11-30) |
| 4 | Escritorio: `pywebview` (servidor + ventana, empaquetado con PyInstaller); Tauri si hace falta pulir | hecha (2026-11-30) |
| 5 | Constructor de modelos: geometría y malla (gmsh), físicas y condiciones de contorno | hecha en 2D con calor y flujo (2026-11-30) |
| 6 | Polímeros en el constructor: material de biblioteca con ley de viscosidad, flujo + calor acoplados con calentamiento viscoso, entrada con caudal y geometrías axisimétricas | hecha (2026-11-30); 3D, regiones y más físicas, pendientes |

## Frontend (fase 2)

`frontend/` (React 19 + TypeScript + Vite; sin más dependencias: la gráfica es SVG propio).

```powershell
cd frontend; npm install; npm run build      # una vez; genera frontend/dist
python -m femsim.server                      # sirve la API y la interfaz en http://127.0.0.1:8765
npm run dev                                  # desarrollo con recarga (puerto 5173; /api va al servidor del 8765)
npm test                                     # lógica pura: caseModel (formulario <-> caso <-> TOML) y resultsModel (tablas, ejes)
```

- `src/caseModel.ts`: el formulario (texto de los campos) ↔ el diccionario del caso ↔ TOML. Solo se envía lo que cambia respecto a los valores por defecto y lo obligatorio, como en un TOML escrito a mano.
- `src/resultsModel.ts`: de los registros de resultados a escalares, columnas (listas del mismo largo) y la tabla de un barrido. Los archivos se muestran por la lista de `/files`, no por las rutas absolutas del resultado.
- `components/CaseEditor.tsx`: tipo, ejemplo, importar/exportar TOML, campos desde el esquema, barrido, validación del servidor en vivo (la de `--dry-run`).
- `components/RunPanel.tsx`: estado, log en vivo (SSE) con barra de progreso, cancelar, borrar, "Editar copia".
- `components/Results.tsx` y `Chart.tsx`: escalares, tabla y gráfica (ejes y escalas a elegir; log por defecto si la columna abarca más de una década), imágenes y archivos.
- Borrador del formulario en `localStorage` (opcional: sin almacenamiento arranca vacío).
- Pendiente de esta fase: probar a mano la importación de un TOML desde el selector de archivos (el endpoint `/parse-toml` está probado).

## Polímeros en el constructor (fase 6)

Lo que hacía falta para que el constructor sirviera al procesado de polímeros (flujo adelgazante, acoplamiento térmico, caudal como variable de control, tubos y capilares). Todo vive en `Source/ModelBuilder.py` y se ejecuta también desde la línea de órdenes.

- **Material de biblioteca.** `[material] file = "..."` aporta densidad, Cp, k y la **ley de viscosidad** (Cross-WLF, Carreau, ley de potencia...); una propiedad escrita en el caso gana a la del archivo; `material.mu` fija la viscosidad y **anula la ley**. Sin archivo, valen las propiedades constantes de la física. El servidor describe un material con `GET /api/materials/{name}` (propiedades, ley, si tiene PVT y cinética) y el constructor muestra su ley y pone sus valores como marcadores.
- **Física `flow_heat`** (flujo y temperatura a la vez): la viscosidad depende de la velocidad de corte y de la temperatura, el **calentamiento viscoso** es una fuente de calor (se puede quitar) y el calor lo arrastra la velocidad calculada (SUPG). Estacionaria. Cada borde admite condiciones de flujo y de calor a la vez (un mismo borde puede llevar `inlet_flow` y `temperature`). La física `flow` con material de biblioteca es **isoterma** a la temperatura que se indique (`physics.temperature`). Con una ley, se resuelve primero la solución newtoniana (viscosidad en reposo) y luego se activa la ley, como hacen `SlitDie` y `CapillaryRheometer`.
- **Condición `inlet_flow`:** el **caudal** de una entrada recta con perfil parabólico. El perfil se deduce de la geometría: cero en un extremo que es pared, con el máximo en el extremo que toca una simetría o el eje (media rendija, tubo), y simétrico si los dos extremos son pared; el máximo se escala para que el caudal discreto sea `q` (por unidad de profundidad, o en m³/s en un modelo axisimétrico).
- **Geometría axisimétrica** (`geometry.axisymmetric = true`, solo `rectangle` o un `.msh` con x ≥ 0): el modelo es el plano meridiano (x = r, y = z); el borde `left` es el eje y necesita `symmetry` (la interfaz la añade sola al activar la casilla). Un rectángulo así es un tubo, un capilar o un barril.
- **Resultados del flujo:** `flow_in_<borde>`, `flow_out_<borde>`, `p_mean_<borde>`, `pressure_drop` (presión media de la primera entrada menos la de la primera salida), `converged` y `newton_iterations`, más el mínimo, máximo y media de cada campo, incluidos `shear_rate` y `viscosity`; el visor muestra todos.
- **Cambios generales:** los ajustes de `[physics]` valen `None` si no se escriben y cada física aplica los suyos (`initial` es 20 °C en calor y 230 °C en flujo con calor); `build()` devuelve ahora también el contexto; las mallas de cuadriláteros que gmsh deja mixtas con tamaños gruesos se rehacen por subdivisión (antes el importador las rechazaba).
- **Verificado** (`Test/test_model_polymers.py`): el flujo con calor del constructor da la misma caída de presión que `SlitDie` (1.2539e6 frente a 1.252e6 Pa, 0.15 %; T máx. 231.21 frente a 231.19 °C); el límite newtoniano de la ley a caudal bajo (3 μ0 q L / H³); un tubo axisimétrico con Hagen–Poiseuille (caída de presión y caudal al 2 %, velocidad en el eje el doble de la media); un canal entre paredes con el perfil simétrico y 12 μ q L / H³; el material y sus prioridades; las comprobaciones con mensajes que nombran la clave; y los ejemplos `dado_fundido.toml` y `capilar_axisimetrico.toml`. El autotest del escritorio (`--selftest`) incluye un fundido con material de biblioteca.
- **Límites:** la malla manda: con `mesh_size` 4e-4 en una rendija de 1 mm la caída de presión se desvía un 8 % de la de malla fina (1 % con 2e-4, 0.15 % con 1.2e-4): hay que refinar a través del hueco. Sigue siendo 2D, un material por modelo, sin PVT ni cristalización (compresibilidad, empaquetado, enfriamiento: son casos propios como `injection`), sin viscoelasticidad, y los bordes de las formas se nombran por su posición.

## Constructor de modelos (fase 5)

Un modelo descrito como datos: geometría con bordes con nombre, material, una física, una condición por borde y un estudio. Es el tipo de caso `model` de `Cases.py`, así que también se ejecuta desde la línea de órdenes (`python -m femsim examples/casos/placa_con_orificio.toml`) y sus resultados salen en el visor como los demás.

- **Núcleo** (`Source/ModelBuilder.py`, sin nada de interfaz). `SHAPES`: formas paramétricas 2D mallables con gmsh (`rectangle`, `rectangle_with_hole`, `annulus`, `disk`), cada una con sus bordes con nombre (`left/right/bottom/top`, `hole`, `inner/outer`, `wall`), triángulos o cuadriláteros; o `shape = "file"`: un `.msh` con grupos físicos (sus grupos de líneas son los bordes). `PHYSICS`: `heat` (conducción: temperatura, flujo saliente, convección, radiación; fuente y temperatura inicial; estacionario o transitorio) y `flow` (Stokes o Navier–Stokes newtoniano: pared, velocidad, salida con presión, simetría; estacionario). Un borde sin condición es el natural de la física. **Añadir una forma o una física es añadir una entrada** a esos diccionarios: el tipo de caso, el servidor y el constructor las leen (`describe()`).
- **Casos** (`Cases.py`): el tipo `model` y una extensión general: un tipo puede declarar `lists` (listas de tablas, `[[bc]]`, cada elemento comprobado como una sección y con su posición en los mensajes) y un `check(params)` semántico que se ejecuta al validar. Las comprobaciones nombran la condición: `bc[2] (left, convection): falta T_ext`, el borde que no existe y los que sí, `hole_radius` que no cabe, el problema estacionario de calor sin ninguna condición que fije la temperatura, etc. Los bordes de un `.msh` solo se conocen al leerlo: ahí lo dice la ejecución.
- **Servidor:** `GET /api/model-builder` (describe formas y físicas), `POST /api/preview-mesh` (malla la geometría **en su propio proceso**, 0.5 s, con tiempo límite, y devuelve la malla con cada borde como grupo de segmentos; `femsim/server/preview.py`), `PUT /api/uploads/{name}` y `GET /api/uploads` (los `.msh` del usuario, en `<carpeta>/_uploads`; solo `.msh`, sin rutas, hasta 50 MB; las ejecuciones los encuentran por `FEMSIM_UPLOADS`).
- **Interfaz** (`components/Builder.tsx`, `MeshPreview.tsx`, `builder/model.ts`): 1) forma y parámetros con la malla a la vista y sus bordes en color (el cursor sobre un borde lo resalta, un clic le pone una condición); 2) física y material; 3) condiciones por borde, con los campos del tipo elegido; 4) estudio; «Calcular» lanza la ejecución y se ve en el visor. Importar/exportar TOML, ejemplos, borrador guardado y «Editar copia» desde una ejecución de tipo `model`. El constructor se baja aparte (three.js).
- **Verificado contra soluciones analíticas** (`Test/test_model_builder.py`): barra lineal (error 1e-8), anillo logarítmico, fuente con extremo aislado (el error baja como h²: 0.065 → 0.005), balance de flujo con convección, régimen transitorio que llega al estacionario, canal de Poiseuille (u_max = 1.501 veces la media, gradiente de presión dentro del 5 %, caudal conservado) y `.msh` leído con sus grupos. `Test/test_model_server.py`: descripción, malla previa con bordes, subidas (extensión, rutas, vacío, roto), un modelo validado, ejecutado y visto por la API.
- **Límites y siguiente paso:** solo 2D (el 3D necesita elegir bordes sobre superficies: caras y no segmentos; `from_cad` ya importa STEP/IGES); un solo material por modelo (sin regiones) y propiedades constantes (sin ley de viscosidad de la biblioteca ni `k(T)`); una sola física (los acoplamientos `Model(psc=[ht, ff])` con Boussinesq o calentamiento viscoso son el paso siguiente natural, y la viscoelasticidad, el flujo multifase y el soplado quedan como casos propios); sin condiciones que dependan de la posición o del tiempo; los bordes de la forma se nombran por su posición, no se dibujan a mano (el croquis interactivo sería otra fase).

## Aplicación de escritorio (fase 4)

La misma interfaz en una ventana nativa, con el servidor dentro del proceso (`femsim/desktop.py`).

```powershell
pip install -e ".[desktop]"
python -m femsim.desktop                  # la ventana (WebView2 en Windows; ya viene con Windows 11)
python -m femsim.desktop --selftest       # arranca, comprueba y resuelve un caso pequeño en su propio proceso; sale con 0 si todo va bien
python -m femsim.desktop --browser        # sin ventana propia: abre el navegador predeterminado
```

- **Servidor en un hilo** (`LocalServer`, uvicorn) en 127.0.0.1 y un puerto libre. Al cerrar la ventana se para, y con él las ejecuciones en curso (antes pregunta si hay alguna). Las ejecuciones están en la carpeta de trabajo (`FEMSIM_WORKSPACE` o `~/.femsim/runs`), así que siguen ahí al volver a abrir.
- **Descargas** ("Descargar TOML", "Guardar PNG"): pywebview las deja con `ALLOW_DOWNLOADS`, con el diálogo "Guardar como". Los enlaces `target=_blank` (imágenes y archivos de una ejecución) se abren en el navegador del sistema, que llega al servidor local mientras la aplicación está abierta.
- **Empaquetado** (`packaging/femsim.spec`, PyInstaller, carpeta con ejecutable):

```powershell
cd frontend; npm run build; cd ..
.venv/Scripts/python.exe -m PyInstaller packaging/femsim.spec --noconfirm --distpath packaging/dist --workpath packaging/build
packaging/dist/femsim/femsim.exe                         # la aplicación (sin consola)
packaging/dist/femsim/femsim-console.exe --selftest      # lo mismo con consola, para diagnosticar
```

  `packaging/launch.py` prepara el ejecutable: sin consola, la salida va a `~/.femsim/femsim.log`; las DLL de MKL (PARDISO) viajan en `Library/bin` y se le indica a pypardiso dónde con `PYPARDISO_MKL_RT`; `freeze_support()` hace que los procesos de las ejecuciones (`spawn`) arranquen el mismo ejecutable. Dentro del paquete van `frontend/dist`, `Source/data/materials` y `examples/casos`; se excluyen pyvista/vtk, gmsh y los cuadernos.
- **Medido (Windows 11, Python 3.13):** compilar tarda ~2 min; la carpeta pesa ~820 MB (JAX, SciPy, MKL). El `--selftest` del ejecutable da la misma caída de presión que desde el código fuente (1.01754e6 Pa, PARDISO). `femsim.exe` abre su ventana ("FEM-sim") y sale solo al cerrarla.
- **Pendiente / límites:** sin instalador (copiar la carpeta; un instalador con Inno Setup o MSIX sería el paso siguiente), sin firma de código (SmartScreen avisará), sin icono propio, solo Windows probado (en macOS/Linux `pywebview` usa WebKit/GTK: no probado); gmsh queda fuera hasta que el constructor de modelos (fase 5) lo necesite; el tamaño se podría bajar quitando lo que la aplicación no usa de JAX/SciPy.

## Visor de campos (fase 3)

- **Servidor** (`femsim/server/meshview.py`): lee `.vtu` (ASCII o base64 sin comprimir, los tipos de `VTK.py`) y da lo que se dibuja: la superficie triangulada (las celdas 2D tal cual; las 3D, solo las caras del contorno, las que pertenecen a una sola celda), el contorno de los elementos y los campos nodales como arreglos base64 de float32/uint32 (un vector llega como módulo y componentes). Las celdas cuadráticas se dibujan subdivididas por sus nodos intermedios (tri6 → 4 triángulos, cara de hex27 → 8), de modo que una solución cuadrática se ve en todos sus nodos. `geometry_id` identifica la malla: los pasos de una serie sobre la misma malla no la reenvían.
- **Endpoints:** `GET /api/runs/{id}/fields` (las series: un `.pvd` con sus pasos en orden de tiempo, o un `.vtu` suelto) y `GET /api/runs/{id}/mesh?file=&geometry=`.
- **Cliente:** `viewer/ViewerScene.ts` (three.js aparte de React: cámara ortográfica sin giro en 2D, perspectiva con órbita en 3D, dibujo bajo demanda, valor interpolado bajo el cursor), `components/FieldViewer.tsx` (campo, mapa de color, rango a mano, malla, encuadrar, PNG, animación de pasos) y `colormap.ts`/`meshData.ts` (lógica pura, con tests). El visor es un trozo aparte (`React.lazy`): three.js solo se baja al abrir una ejecución terminada.
- **Qué casos dan campos:** los que escriben VTU con `output.vtk = true`: `slit_die`, `capillary_rheometer` e `injection` (nuevo: `fill_time`, `pressure`, `fill_factor`, `frozen_fraction`). Sin `vtk` el visor lo dice.
- **Límites conocidos:** solo VTU sin comprimir (ParaView comprime por defecto: guardar con Compressor = None); el JSON/base64 es cómodo, pero una malla 3D de millones de caras pediría un formato binario aparte; no hay deformada (warp), cortes, isosuperficies ni vectores como flechas; un solo `Piece` por archivo.

## API (fase 1)

Ver la cabecera de `femsim/server/app.py`. Resumen: `GET /api/case-types`, `/materials`, `/examples`; `POST /api/validate` (422 con el mensaje de `Cases`, que nombra la clave); `POST /api/runs`; `GET /api/runs/{id}/events` (SSE, reanuda con `Last-Event-ID`); `POST /api/runs/{id}/cancel`; `DELETE /api/runs/{id}`; `GET /api/runs/{id}/files[/ruta]`. Documentación interactiva en `/api/docs` con el servidor en marcha.

## Cosas a tener en cuenta

- Los resultados de un caso pueden contener rutas absolutas (`results['plot']`, `results['vtk']`): la interfaz debe usar la lista de `/files`, no esas rutas.
- Solo hay tres tipos de caso (`slit_die`, `capillary_rheometer`, `injection`). El alcance de la GUI es el de los tipos registrados: el cuello de botella real es declarar más físicas como casos (calor, flujo, multifase, soplado).
- La dependencia `femsim[server]` no es obligatoria para el resto del paquete.
- `max_parallel` (`--jobs`) limita ejecuciones simultáneas: cada una puede usar mucha CPU y memoria (PARDISO, JAX).
