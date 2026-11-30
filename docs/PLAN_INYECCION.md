# Plan: simulación de inyección tipo Cadmould

Documento de traspaso para ampliar el llenado Hele-Shaw de FEM-sim hacia un simulador de inyección completo: llenado, compactación,
enfriamiento del molde, orientación de fibras y alabeo sobre piezas reales importadas de CAD. Se leen primero este archivo,
`docs/ESTADO.md` (estado y validación de cada física), `docs/PLAN_3D.md` (fases 0–6 del 3D, en particular la 6) y `docs/PLAN_ETAPA17.md`.
Escrito el 2026-11-09, sobre `test-branch` en el commit `8457e37`; las 46 suites de `run_tests.py` pasaban.

## Veredicto: viable por fases, con un módulo grande nuevo (alabeo)

Cadmould resuelve el llenado sobre una malla de superficie de la pieza con el espesor asignado localmente: una formulación tipo
Hele-Shaw, no Navier–Stokes 3D. Es la misma familia que `Source/Physics/HeleShaw.py` sobre la superficie media (fase 6 del 3D), así que el
núcleo físico del llenado ya está. Lo que falta es: (1) llegar a la malla con espesor desde un sólido CAD, (2) el sistema de alimentación,
(3) la orientación de fibras, (4) el molde con sus canales y el ciclo, (5) la mecánica de sólidos para el alabeo, y (6) velocidad y
validación. No se ha comparado con Cadmould en detalle: lo dicho de él es lo públicamente conocido, y los resultados de FEM-sim deben
validarse con soluciones exactas y piezas medidas, no contra otro programa.

## Lo que ya existe

| Capacidad | Dónde | Estado |
|---|---|---|
| Llenado no isotermo, Cross–WLF, frente, isócronas | `HeleShaw.fill`, `setThermal` | validado (ver `ESTADO.md`) |
| T(z) por celdas en el espesor, capa congelada, calentamiento viscoso | `setThermal(cells=...)` | validado |
| Llenado compresible y compactación con Tait, contracción volumétrica | `setDensity`, `pack`, `shrinkage`, `switchover` | validado |
| Cristalización | `setCrystallization`, `Source/Physics/Crystallization.py` | validado (parámetros de otro iPP) |
| Piezas plegadas y uniones en T sobre la superficie media | `Mesh.from_gmsh_model(surface=True)`, fase 6 | validado con la división exacta x_i = h_i s(t) |
| Líneas de soldadura (enrollamiento), aire atrapado, fuerza de cierre, esfuerzo en la pared | `Ejemplo_Llenado_Pieza_3D.ipynb` | posproceso en el cuaderno, no en la librería |
| Conducción 3D con CG+AMG | `HeatTransfer` en 3D, fase 1 | validada, no acoplada al llenado |
| Ajuste de materiales (Cross–WLF, Tait) | `Source/Physics/Fitting.py` | POLYFORT FPP 30 GFC K1079 ajustado |

## Lo que falta (inventario)

| Bloque | Qué hace falta | Dificultad |
|---|---|---|
| Rendimiento | ~~el llenado avanza un nodo por paso: la caja de 1850 nodos tarda 29 min~~ hecho en la fase 0 (83 s con `batch=0.1`); falta el llenado compresible y el empaque por lotes, y bajar de unos minutos en 10⁴ nodos | hecho en parte |
| Geometría desde CAD | importar STEP/STL (gmsh OCC lo lee), malla de superficie y espesor local medido en el sólido | alta |
| Sistema de alimentación | elementos 1D (bebedero, canales, canal caliente, entradas) acoplados a la superficie | media |
| Orientación de fibras | Folgar–Tucker con RSC o MRD y un cierre (híbrido, IBOF), por capa del espesor | media–alta |
| Molde y ciclo | conducción 3D del molde con canales de refrigeración, ciclo repetido hasta régimen, tiempo de enfriamiento | media–alta |
| Alabeo | física estructural nueva (no hay ninguna en `Source/Physics`): termoelasticidad con deformación inicial de la contracción, anisótropa por orientación | alta |
| Materiales | base de datos (reología, PVT, cinética, térmicas, mecánicas, fibra) en un formato propio | baja–media |
| Validación | piezas medidas: presión en cavidad, tiros cortos, peso, alabeo | depende de datos del usuario |
| Interfaz y optimización | estudios de entrada y ventana de proceso, tipo Varimos | opcional, al final |

## Plan por fases (cada una con pruebas, documentación y petición de commit)

| Fase | Qué | Criterio para seguir |
|---|---|---|
| 0. Rendimiento del llenado | perfilar (`cProfile`) `fill` y `_pack_step`; llenar varios nodos por paso (todos los que se completan dentro de una tolerancia de tiempo), reutilizar la estructura de la matriz de presión, vectorizar el perfil T(z) por nodos | las suites de Hele-Shaw dan los mismos resultados dentro de su tolerancia; la caja de la fase 6 al menos 10 veces más rápida; medir hasta 2·10⁴ nodos |
| 1. Geometría desde CAD | **1a:** sólido STEP → malla de superficie y espesor por trazado de rayos opuesto a la normal (con filtro de ángulo y de esquinas); **1b:** flujo de doble superficie (*dual domain*): las dos pieles emparejadas, con conectores en los bordes para que el frente avance igual en ambas; alternativa más simple: superficie media dada por el usuario en CAD | una placa sólida da el mismo llenado que la superficie media de la fase 6; la caja como STEP frente a la caja de superficie media; espesor exacto en placas, cuñas y nervios |
| 2. Sistema de alimentación | elementos `line` con sección circular, trapezoidal o semicircular; canal frío (capa congelada como en la cavidad) y caliente (pared a T fija, sin capa congelada); acople al nodo de entrada; molde de varias cavidades | ley de potencia en tubo frente a la solución exacta; dos cavidades simétricas llenan a la vez; molde de familia: el desequilibrio cambia con el diámetro del canal como predice el balance de caudales |
| 3. Orientación de fibras | tensor de orientación a₂ por capa del espesor (las celdas de `setThermal`); Folgar–Tucker con RSC o MRD; cierre híbrido e IBOF; transporte con la velocidad media de la capa y gradiente en el espesor | estado estacionario de Folgar–Tucker en corte simple frente a la integración con `solve_ivp`; periodo de Jeffery sin interacción; estructura piel–núcleo en una placa; comparar con datos publicados (tomar los valores de las fuentes, no de memoria) |
| 4. Molde y ciclo | malla 3D del bloque del molde con canales (gmsh), conducción con `HeatTransfer`, convección en canales (Dittus–Boelter o Gnielinski en 1D), acople con la pieza por el HTC y el flujo de calor de las capas; ciclo repetido hasta régimen; criterio de expulsión | placa en molde frente a la conducción 1D exacta; balance de energía del ciclo; convergencia del ciclo; la temperatura de la pared cae hacia la constante actual cuando el molde conduce mucho |
| 5. Alabeo | termoelasticidad lineal nueva: sólido (tet10 sobre la pieza extruida desde la superficie) o lámina; deformación inicial por la contracción (isótropa primero, luego anisótropa por orientación con Mori–Tanaka y promedio de orientación); tensiones residuales por capa | tira bimetálica (Timoshenko) y placa con gradiente térmico frente a las soluciones exactas; placa con contracción en el espesor asimétrica; rigidez de un compuesto unidireccional frente a Mori–Tanaka |
| 6. Materiales y validación | formato de material en archivo (JSON) con todas las propiedades; validación con piezas del usuario: presión en cavidad, tiros cortos, peso, alabeo | errores medidos y documentados en `ESTADO.md`; sin datos medidos esta fase no se cierra |
| 7. Estudios de proceso (opcional) | barridos de posición de entrada, tiempo de llenado y presión de compactación; optimización simple (curva U ya hecha en el cuaderno) | después de 0–6 |

Orden recomendado: 0 → 1 → 2 → 3 → 4 → 5. La fase 0 va primero porque todas las demás multiplican el coste del llenado; con 0–2 ya hay un
simulador de llenado y compactación útil sobre piezas reales. La 3 es esencial para materiales con fibra (el POLYFORT tiene 30 % de vidrio)
y la 5 depende de 3 y 4.

Fuera de alcance salvo decisión: flujo 3D de volumen en piezas gruesas (Navier–Stokes de dos fases: en 2D el conjunto de nivel con un salto
de viscosidad de 10⁴ no fue fiable), inyección asistida por gas o agua, sobreinyección y bicomponente, espumado, paralelismo MPI.

## Cómo implementarlo con eficacia

- **Medir antes de optimizar** (fase 0) y conservar las suites actuales de Hele-Shaw como regresión: cualquier aceleración debe dar los
  mismos resultados.
- **Reutilizar lo hecho:** las celdas del espesor de `setThermal` sirven para la orientación y las tensiones residuales; `HeatTransfer` 3D
  para el molde; los campos vectoriales y la tangente automática de jax para la elasticidad.
- **Soluciones exactas primero**, piezas reales después; mallas pequeñas en la suite y estudios de malla aparte (`Test/manual/`).
- Los posprocesos del cuaderno (soldaduras por enrollamiento, aire atrapado, fuerza de cierre) pasan a la librería cuando se usen en más
  de un ejemplo, con su prueba.
- Documentar en `docs/ESTADO.md`, `docs/PLAN_ETAPA17.md`, este archivo (apartado Avance) y `README.md` en el mismo commit de cada fase.

## Convenciones de trabajo (las de este proyecto)

- Hablar en español. Implementar, validar y documentar; **pedir aprobación antes de cada commit; nunca push**. Informar con honestidad lo
  que no se logró y lo que no se verificó.
- Mensajes de commit en español sin acentos, terminando en `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Pruebas con `.venv/Scripts/python.exe run_tests.py`; `docs/` está en `.gitignore`: añadir con `git add -f docs/...`.
- Salidas generadas (`resultados_vtk`, `Logs`, `.vtu`) no se suben. Archivos descargados (CAD de terceros incluido): carpeta propia y
  `python -I`.
- gmsh 4.13.1 instalado (lee STEP con OCC).

## Avance

- **Fase 0 hecha (2026-11-09): rendimiento del llenado.** Perfil: un paso por nodo y coste N² (kernel de la fluidez 33 %, temperatura
  27 %, SuperLU 22 %). `fill(batch=f)` avanza hasta que se llena la fracción f del frente; el exceso de los nodos que se llenan antes
  pasa a sus vecinos con su calor (masa y energía exactas). Convección de la temperatura con BiCGSTAB sobre filas escaladas,
  ensamblaje de patrón fijo, kernel solo en los elementos con fundido. `batch=0` (por omisión) reproduce el código anterior a 2e-10 K.
  Caja de `Example_Filling_Box_3D.py` (1850 nodos): 1296 s → 318 s con lote 0 y 83 s con lote 0.1 (15.6 veces; presión +0.07 %,
  tiempos de llenado a 0.9 ms rms). Escalado de la pieza del cuaderno con lote 0.1: de 562 a 16450 nodos en 11 a 947 s (pasos ~√N, tiempo ~N^1.35, 0.61 GB), y a 3.5 mm
  7.3 veces más rápido que nodo a nodo. `Test/test_hele_shaw_batch.py`
  (5 pruebas), `Test/manual/hele_shaw_scaling.py`. **Sin hacer:** lotes en el llenado compresible y en el empaque (con lotes la presión
  divergía con un fundido casi incompresible: ahora los rechaza), y el kernel y Newton (unas 6 iteraciones por paso) siguen dominando.
- **Fase 1 hecha (2026-11-12): piezas desde CAD como doble superficie.** `Source/Pre_processing/DualDomain.py`: el sólido (STEP con
  `DualDomain.from_step`, o el modelo de gmsh) → pieles y bordes por rayos, espesor por triángulo, enlaces de cada nodo al punto opuesto.
  `HeleShawFilling.from_dual_domain`: medio espesor por piel y enlaces que conducen c (p_i − Σ w_k p_k) desde los nodos llenos (con los
  nodos vacíos del triángulo creaban masa; como laplaciano i–k, un atajo dejaba la presión un 85 % baja). Espesor exacto en placa y
  nervio, cuña h cos θ en la cara inclinada (2e-4); tira sólida: masa 1e-13, la misma presión en ambas pieles, presión de entrada a un
  volumen de control de la exacta, también con la entrada en una sola piel; no isoterma igual a la superficie media de los mismos
  triángulos (+0.23 %); la caja como STEP (`Example_Filling_Box_STEP.py`) frente a su superficie media: presión −3 %, capa congelada
  31.9 frente a 32.5 %, tiempos de llenado iguales a 0.01 s. `Test/test_dual_domain.py` (6). **Sin hacer:** compresible y empaque con
  enlaces, enlaces en esquinas de 90° y raíces de nervios, y piezas gruesas.
- **Fase 2 hecha en parte (2026-11-12): sistema de alimentación con canal caliente.** `Source/Physics/Runners.py`: fluidez de un tubo
  circular (exacta newtoniana y ley de potencia) y la red (`RunnerSystem`: tramos, entrada de la máquina, entradas puntuales o en abanico);
  `HeleShawFilling.addRunners`: una sola presión con la cavidad, Newton con la tangente de los tubos y búsqueda lineal, el frente corre por
  los canales y entra por las entradas. Validado: frente del canal a medio elemento de la presión exacta, cavidades simétricas iguales a
  5e-16, molde de familia a 0.6 % del balance de caudales y su desequilibrio al cambiar el diámetro de una rama; `Example_Family_Mold.py`
  equilibra dos placas estrechando la rama de la pequeña (2.77 mm). `Test/test_runners.py` (6). **Sin hacer:** el compresible y el empaque a través de la red (los rechaza), secciones no circulares (el canal frío está en la fase 2b, abajo).
- **Prueba con una pieza real (2026-11-13): `Ejemplo_Llenado_Carcasa_Canal_Frio.ipynb`.** Carcasa de mando de ABS (60 × 150 × 12.5 mm, 22 040 mm³)
  con canal frío simple (bebedero de 6 mm × 40 mm y entrada de 3 mm × 1.5 mm), frente a la simulación `002` de Cadmould (entrada lateral, 16.35 cm³/s).
  El `.SLDPRT` no se lee: la geometría sale de la malla `*.cfe` de Cadmould (superficie cerrada con espesores; 22 740 triángulos), que se entrega a
  `DualDomain` con las caras recuperadas por ángulo de arista (25°): 14 pieles, 20 593 triángulos, 11 183 nodos, espesor igual al de Cadmould (mediana 1.000),
  cavidad 21.40 cm³ (−2.9 %). Sin canal: tiempo por volumen igual (0.6 %), presión de entrada 0.79 a 0.88 de la de Cadmould, fuerza de cierre en y
  0.71 a 0.77, temperatura del frente 180.6 a 215.1 °C (Cadmould 183.2 a 215.7). Canal frío: +4.26 MPa constantes (la caída exacta de los dos tubos, 4.28),
  +0.063 s; su capa congelada (0.03 mm por pared) sube 0.1 MPa, y con 0.5 mm, 2.5 MPa. **Descubierto:** (1) una entrada puntual en una cara con el
  acoplamiento por defecto de `from_dual_domain` (20) no convergía al empezar (Newton sin la derivada de los enlaces): **corregido** (2026-11-13) con
  `HeleShawFilling._link_tangent` (derivada de c = coupling·max D respecto de p, en los dos Newton; frente a diferencias finitas 6e-7; pieza real: 6 a 8
  iteraciones por paso con 20, frente a 10-14 con 1; `Test/test_dual_domain.py::test_link_tangent` y `test_point_gate_on_a_face`); **pero** con 20, 35 de 610 pasos (42 de 617 con canal) agotan las 50 iteraciones de Newton (4 hacia el 33 % del llenado, el resto después del 86 %; el residuo se
  queda en 3e-5 y la tangente de los enlaces sí coincide con diferencias finitas): causa sin encontrar; presión suave, −2 % frente a acoplamiento 1; (2) escalón de
  presión de 4.8 MPa en 1.3 ms al 96 % del llenado, sin explicar, que Cadmould no tiene. Cada llenado tarda 15 a 25 min (11 183 nodos); la caché está
  en `resultados_vtk/`. **Sin hacer:** derivada de los enlaces en la tangente, `D3` en la viscosidad Hele-Shaw, STEP de la pieza, casos `001` y `006`.
- **Fase 2b hecha en parte (2026-11-18): canal frío.** `addRunners(system, cold=True, T_wall, htc, cells, viscous_heating)`: cada tubo (tramos y entradas)
  lleva T(r) en celdas (afinadas hacia la pared), enfriado por conducción a T_wall a través de htc, calentado por la disipación viscosa y arrastrado por
  el flujo celda a celda (esquema ascendente implícito; primero la conducción y después el arrastre, así la entalpía de un tubo estacionario es
  exacta). El caudal de cada celda sale del perfil de velocidad del tubo (`_tube_kernel`: S, dq/dG, flujos y calor por celda, jax); una celda
  más fría que T_noflow no fluye y el tubo pasa por la luz que queda; un tubo congelado en todo su radio no conduce (si cierra la salida del
  molde: tiro corto). En los nodos, cada celda de los tubos que salen recibe la mezcla celda a celda de los que llegan (tubos en serie del mismo
  diámetro: el perfil pasa intacto; con caudales de celda distintos la entalpía no se conserva exactamente). El fundido que entra a la cavidad
  lleva la temperatura de mezcla de la entrada (`_gate_T`). `Test/test_cold_runner.py` (7). **Sin hacer:** el empaque a través de la red, el
  elemento a medio llenar usa el volumen entero del tubo, secciones no circulares, pasos grandes frente al tiempo de residencia (el estado estacionario
  del esquema depende del paso: 1.4 % con τ/10 y 0.65 % con τ/20 en Graetz), el cuaderno de la carcasa todavía con el canal de diámetro fijo.
- **Fase 3, núcleo hecho (2026-11-18): orientación de fibras.** `Source/Physics/FiberOrientation.py`: tensor A de segundo orden con Folgar–Tucker
  (ξ = (r²−1)/(r²+1), C_I), cierres lineal, cuadrático e híbrido (f = 1 − 27 det A), `FolgarTucker.advance` (RK4 por subpasos de 0.02 de
  deformación, por lotes sobre cualquier número de estados) y `velocity_gradient_shear` (cortadura en el espesor). `Test/test_fiber_orientation.py` (5).
  **Acoplado al llenado (2026-11-18):** `HeleShawFilling.setFibers(model, A0)`: un tensor por celda del espesor y por nodo (seis componentes, `A6`), transportado
  con la misma convección por celdas que la temperatura (columnas añadidas a `_convection_solve`; la entrada lleva A0) y, tras cada paso, Folgar–Tucker
  con L = −γ̇ e nᵀ (γ̇ de la celda según el kernel de la fluidez, e = −∇p del nodo, n la normal del elemento; mitad del espesor desde el plano medio); las
  celdas congeladas no se mueven. `orientation()` y `mean_orientation('thickness' | 'flow')`. `FolgarTucker.advance` elige los subpasos por estado (potencias de 2)
  y A4 : D se calcula en forma cerrada. `Test/test_hele_shaw_fibers.py` (3): estado estacionario de la cortadura a 1e-4 frente a `solve_ivp`.
  **Sin hacer:** el llenado compresible y el empaque (dejan los tensores como están), IBOF (coeficientes de la fuente), el estiramiento en el plano y el flujo de
  fuente (sin ellos no hay estructura piel–núcleo real: el centro solo tiene la historia de la cortadura), el signo de las componentes según la normal en
  superficies, C_I y r del POLYFORT, la comparación con datos publicados y la salida a VTK. **Coste:** la orientación domina el llenado (tira de 60 nodos × 20
  celdas: de unos 5 s a unos 45 s con `max_strain` 0.2); en la carcasa de 11 183 nodos hará falta compilarla (jax) o reducir celdas antes de usarla.
- **Fase 4a hecha (2026-11-18): el molde.** `Source/Physics/Mold.py`: conducción transitoria en un bloque (hex8/tet4/quad4/tri3, propiedades constantes) con el calor
  de la cavidad en los nodos de una interfaz (`setInterface(caras)`), convección en las demás caras (`addConvection(caras, h, T_ext)`: canales de refrigeración y exterior),
  Euler implícito con CG diagonal (o LU con `direct=True`), conservativo (`energy()`, `heat_in`, `heat_out`). `HeleShawFilling.setMold(mold)`: cada nodo de la cavidad toma
  la temperatura de pared del nodo de interfaz más cercano (en vez de `T_mold`) y le entrega el flujo de la pared × el área en planta que cubre × su llenado, en cada paso
  de temperatura (acople escalonado: la pared de un paso es la del inicio; estable mientras htc·dt sea pequeño frente a ρcp·dx/2 del molde); la cavidad es el medio espesor
  de una pieza simétrica (una pared por columna; las pieles de una doble superficie, una pared cada una). `HeleShawFilling.cool(duracion, dt)`: el fundido en reposo se
  enfría (las fibras no se mueven) y `cavity_energy()`. `Test/test_mold.py` (5). **Sin hacer:** el ciclo repetido hasta régimen (4b: llenado, empaque, enfriamiento,
  expulsión y siguiente inyección con el molde que conserva su temperatura), los canales como elementos 1D con Dittus–Boelter y temperatura del refrigerante que sube (4c),
  el mallado del bloque del molde con canales desde gmsh y la correspondencia con mallas que no coinciden (hoy el nodo más cercano), el criterio de expulsión, las dos
  mitades del molde distintas en una pieza de plano medio, y el acople iterado si htc·dt crece.
- **Fase 4b hecha (2026-11-18): el ciclo.** `Source/Physics/Cycle.py`: `MoldCycle(build, mold, T_eject, t_open, ...)`; `build()` da una cavidad nueva y configurada en cada ciclo (la
  función del usuario: malla, espesor, `setThermal`, entradas o canales, fibras), el ciclo le pone el molde (`setMold`) y hace llenado (`fill_options`) → `after_fill(filling)`
  (empaque, por ejemplo) → enfriamiento en pasos de `dt_cool` hasta el criterio de expulsión (`'core'`: mayor temperatura del centro de los nodos llenos; `'mean'`; o una función) o
  `t_cool_max` → molde abierto `Mold.rest(t_open, dt_open, h_air, T_air)` (la interfaz pierde calor al aire; `heat_open`). `run(max_cycles, tol)` repite hasta que el molde al
  inicio del ciclo cambia menos de `tol` °C respecto del anterior; cada ciclo informa tiempos, calor del fundido, de los canales y del aire (el cambio de energía del molde es
  la diferencia), presión máxima, temperatura de la superficie al inicio y la deriva. `Test/test_cycle.py` (4). **Sin hacer:** acelerar el régimen (el modo lento decae a
  0.78 por ciclo: 26 ciclos; extrapolar o acoplar con un molde reducido), el empaque y la contracción dentro del ciclo con molde (`pack` no lleva todavía `setMold` probado), los
  canales de refrigeración con temperatura del refrigerante que sube (4c), el criterio de expulsión por rigidez (hoy temperatura), el ruido de 2 % en la presión de ciclo a ciclo
  (no eran los lotes del frente sino el corte de la capa congelada por celdas: `setThermal(smooth_freeze=True)`, bloque 8 de `PLAN_LIMITACIONES.md`).
- **Fase 4c hecha (2026-11-18): canales de refrigeración.** `Source/Pre_processing/MoldMesh.py`: `block_with_channels(size, [(p0, p1, d), ...], element_size)` malla con gmsh
  (OCC) un bloque menos cilindros con grupos `cavity` (cara superior z = 0), `channel_k` y `outer`. `Source/Physics/Cooling.py`: `Channel(points, d, flujo, T_in, coolant)` con
  Nusselt de Gnielinski (o Dittus–Boelter; laminar 3.66 con mezcla hasta Re = 4000) y propiedades constantes del agua; por estaciones de cinco diámetros el refrigerante se
  marcha con la exponencial exacta de un tramo con pared a T constante, el molde ve h_eff = h π d L / área de las caras (conserva la conductancia del tubo aunque la malla sea un
  polígono) y la temperatura media T_eff = T_w − q/(h π d L), de modo que lo que da el molde es lo que toma el refrigerante. `Mold.addChannel(channel, caras)` itera refrigerante y
  pared en cada paso (hasta 12 veces, 1e-7 °C). `Test/test_cooling.py` (5). **Sin hacer:** circuitos en paralelo y colectores (una `Channel` por circuito, sin reparto de caudal), propiedades
  del agua con la temperatura, la pérdida de presión y la bomba, la validación de h con medidas (la correlación es de la literatura, no de este molde), canales que no son rectos con
  codos (el eje es una poligonal pero la malla los hace con `block_with_channels` solo rectos), mallas del molde que no coinciden con la cavidad y el criterio de expulsión.
- **Fase 5, primera parte hecha (2026-11-19): alabeo de una placa.** `Source/Physics/Elasticity.py`: elastostática lineal 3D (tet4, tet10, hex8, hex27) con rigidez 6×6 en notación
  de Voigt (por elemento si cambia: la orientación de las fibras la cambia) y **deformación inicial** ε* (constante, por elemento, por nodo, por punto de Gauss o función de x, y, z);
  condiciones de contorno por eliminación (`fix`, `fix_where`) o, en un cuerpo libre, sin los modos rígidos (multiplicadores de Lagrange: las cargas de una deformación inicial están
  autoequilibradas); tensiones C(ε − ε*), energía y proyección a los nodos. `Source/Physics/Warpage.py`: `cool_columns` (el espesor entero con las dos caras a temperaturas distintas y
  contacto propio), `shrinkage_strain` (la contracción isótropa del PVT de Tait entre T y T_amb a presión ambiente), `curvature` (la fórmula) y `PlateWarpage` (la placa como sólido hex27
  con una capa por celda de la columna). Modelo: la pieza sale del molde con el perfil T(z) y se toma **sin tensión en ese estado** (las capas calientes relajadas); cada capa quiere
  contraerse lo que dice el PVT entre su temperatura y la ambiente; lo que no pueden contraer a la vez curva la placa y deja tensiones. `Test/test_elasticity.py` (4) y
  `Test/test_warpage.py` (4). **Sin hacer:** (1) la presión congelada del empaque y la historia de solidificación de cada capa dentro del molde (la tensión que acumula antes de
  expulsar), que hoy no están; (2) la anisotropía por las fibras (Mori–Tanaka con el tensor de orientación: la prueba de la rigidez del compuesto unidireccional frente a Mori–Tanaka del
  plan); (3) piezas que no son placas planas (la malla de volumen de una pieza CAD y la correspondencia de sus capas con las pieles de la doble superficie: la distancia a la piel da la
  posición en el espesor) y la variación en el plano; (4) las dos mitades distintas dentro del ciclo con molde (hoy `cool_columns` toma las dos temperaturas de pared como dato); (5) la
  comparación con alabeos medidos: sin ella esta fase no está validada para predecir, solo frente a soluciones exactas.
- **Fase 5c hecha (2026-11-19): fibras anisótropas en el alabeo.** `Source/Physics/Micromechanics.py`: tensor de Eshelby del esferoide (Tandon–Weng; esfera, cilindro y
  disco), Mori–Tanaka de Benveniste para el compuesto unidireccional (axis 1, isotropía transversal: `mori_tanaka_ud`, `engineering_constants`), **promedio de orientación** de Advani y Tucker
  con A y A4 (`orientation_average`; con el cierre híbrido de `FiberOrientation`), contracción del compuesto unidireccional por Rosen–Hashin (`shrinkage_ud`) y `oriented_material`: la rigidez
  del promedio y la deformación inicial tal que su tensión es el promedio de las tensiones térmicas de las orientaciones. `Warpage.mirror_orientation` (los tensores de la otra mitad del espesor,
  reflejados), `fiber_layers` (rigidez y deformación inicial por capa), `PlateWarpage.set_layers` y `curvatures`, `laminate_response` (teoría clásica de laminados con las capas reducidas a
  tensión plana). `Elasticity.set_stiffness`. `Test/test_micromechanics.py` (6). **Sin hacer:** (1) el PVT del archivo del POLYFORT es el del compuesto, no el de la matriz: usarlo como deformación
  de la matriz sobreestima la contracción (hace falta el PVT de la matriz y su fracción de fibra, o descontar la parte de la fibra); (2) cierre de la orientación más fino que el híbrido (IBOF) y
  la orientación real del llenado en lugar de la cortadura sintética de la prueba; (3) fibras con distribución de longitudes; (4) las piezas que no son placas y la correspondencia con las pieles;
  (5) la comparación con medidas: la contracción anisótropa tiene el sentido correcto (menos en la dirección del flujo) pero no está calibrada.
- **Fase 5d hecha (2026-11-19): alabeo de piezas CAD.** `Source/Physics/PartWarpage.py`: `volume_mesh_from_step` (tet10 con gmsh, coordenadas a m); `PartWarpage(dual, malla)`: para cada punto de Gauss del
  sólido, el punto más cercano de las pieles (`closest_on_triangles`, exacto, entre los triángulos de los k centroides más próximos), la distancia d, el espesor h del nodo y r = 1 − 2d/h (1 en la
  pared, 0 en el plano medio); `sample` interpola las columnas de los tres nodos en el plano y entre los centros de las celdas en r; `set_material` toma T y A por celda, la contracción del PVT de la matriz
  y el material orientado (`Micromechanics.oriented_materials`, vectorizado) y los muestrea; `cool_to_ejection` enfría las columnas (espejadas, las dos caras a la temperatura del molde) hasta que el
  núcleo más caliente baja a la de expulsión, de modo que las paredes finas acaban más frías. `Elasticity` acepta la rigidez por punto de Gauss. `Test/test_part_warpage.py` (4) y
  `examples/Example_Warpage_Box_STEP.py` (3 min: llena con canal frío y fibras, enfría y da 0.23 mm de desplazamiento con fibras y 0.29 mm isótropo; sin medidas). **Sin hacer:** (1) las dos caras del molde a
  temperaturas distintas en una pieza (necesita emparejar las dos pieles de cada pared: hoy cada piel se enfría con las dos caras a la misma temperatura); (2) la historia de solidificación dentro
  del molde y la presión congelada del empaque; (3) el PVT de la matriz en vez del del compuesto; (4) la correspondencia en las esquinas y uniones en T (hay un 2 % de puntos a más de medio espesor
  de una piel, tomados como plano medio); (5) la comparación con alabeos medidos, sin la cual no hay predicción validada; (6) las tensiones residuales de la cavidad (el cuerpo parte sin tensión en el estado caliente).
- **Fase 5e hecha (2026-11-19): dos mitades del molde distintas.** `PartWarpage.face_temperatures(caras)` (un diccionario {cara del dominio dual: T}, o una función de los puntos y las normales
  salientes de los nodos: el lado del molde sale de la geometría), `opposite()` (el punto de la piel de enfrente de cada nodo por los enlaces del dominio dual; sin enlace, el nodo es su propio opuesto),
  `node_normals()` y `cool_paired(...)`: la columna del espesor entero de un nodo es la de su opuesta (invertida, con su temperatura de cara en el primer extremo) seguida de la propia (con la suya en
  el otro), se enfría hasta que el núcleo más caliente baja a la temperatura de expulsión y cada piel se queda con su mitad. Con las dos mitades iguales da exactamente `cool_to_ejection`.
  `cool_columns` admite una temperatura de cara por columna. `Test/test_part_warpage.py` (7) y el ejemplo de la caja con mitades a 40 y 80 °C. **Sin hacer:** (1) el llenado y el empaque con las dos mitades a
  temperaturas distintas (la cavidad sigue simétrica: la asimetría entra solo en el enfriamiento posterior al llenado; en el molde cerrado, con `setMold` de dos mitades, haría falta enfriar cada
  piel con su molde); (2) la historia de solidificación y la presión del empaque; (3) el PVT de la matriz; (4) la comparación con medidas; (5) mitades que cambian de lado dentro de una misma pared (esquinas y raíces de
  nervios sin enlace se toman como pared de dos mitades iguales).
- **Fase 5f hecha (2026-11-19): el PVT de la matriz.** La ley PVT del archivo del POLYFORT es la del grado con 30 % de vidrio, no la de la matriz (con la regla aditiva de volúmenes específicos su
  matriz saldría a 913 kg/m³ de densidad: la del polipropileno). `PartWarpage.set_material(..., pvt_is='composite', fibre_alpha=5e-6)` toma la ley como la del compuesto y busca la deformación de la
  matriz que, por el mismo modelo con fibras al azar, da la contracción medida: `Micromechanics.isotropic_shrinkage_coefficients` da (a, b) (la deformación inicial isótropa es a eps_m + b eps_f) y
  eps_m = (eps_c − b eps_f)/a; así una pieza con fibras al azar se contrae exactamente lo que dice la ley (1e-9, sin tensión) y la orientada, menos a lo largo del flujo y más a lo ancho.
  `Warpage.fibre_volume_fraction` da la fracción de volumen (0.133) de la de masa. Con la ley leída como matriz (`pvt_is='matrix'`, el modo anterior) la pieza se contraía solo un 72 % de lo medido.
  **Sin hacer:** (1) la rigidez de la matriz (1.5 GPa, constante con la temperatura) y la relación de aspecto efectiva son supuestos: a depende de ellas (a = 0.70) y con ella el valor de la matriz
  inferido; (2) una ley PVT de la matriz sola, si se mide, entra con `pvt_is='matrix'`; (3) la contracción de la fibra por el vidrio es el coeficiente supuesto de 5e-6 1/K; (4) la comparación con medidas de
  contracción en la dirección del flujo y transversal, que es la que calibraría `a`, `r` y `C_I`.

## Primeros pasos de la nueva sesión

1. Leer este archivo, `docs/ESTADO.md` y la fase 6 de `docs/PLAN_3D.md`; correr la suite completa para la línea base.
2. Fase 5 (continuar): llenado y empaque con las dos mitades distintas, historia de solidificación, validación con datos medidos (contracción longitudinal y transversal); empaque dentro del ciclo con molde y a través de la red, el cuaderno de la carcasa con `cold=True` y orientación; hechas las fases 0, 1, 2, 3, 4 y una primera parte de la 5.
