# FEM-sim: simulador de elementos finitos

FEM-sim es un simulador de elementos finitos en Python (1D, 2D, axisimétrico y 3D): conducción de calor, transporte de especies,
Darcy, flujo de fluidos newtonianos y no newtonianos (Navier–Stokes, Stokes, turbulencia), viscoelasticidad y llenado de moldes de
inyección de polímeros (Hele-Shaw 2.5D, empaque, cristalización, piezas desde CAD). Se organiza por capas (geometría, física,
condiciones de contorno y solvers) que se amplían por separado. La tabla de abajo detalla qué está operativo y cómo se validó.

## Instalación y primer uso

```bash
pip install -e .            # paquete `femsim` (alias de `Source`); extras: .[amg], .[mesh], .[all]
```

```python
from femsim.core import Model          # igual que `from Source.core import Model`
...
model.solve()                          # estudio estacionario, tipo (lineal o no) detectado y solver 'auto'
model.solverConfiguration(Study='transient', Method='direct', timeScheme='BDF2', totalTime=2.0)   # opciones como cadenas
```

Los ejemplos están en [examples/](examples/) (ejecútelos desde cualquier carpeta; escriben sus salidas en la carpeta actual). El
registro de la sesión se guarda en `Logs/` al primer mensaje; `femsim.logger_config.configure_logging(log_dir=..., console_level=...)`
cambia la carpeta y el nivel de consola.

Durante el cálculo: `model.solve(on_iteration=f, on_step=g)` llama a sus funciones en cada iteración o paso (devolver `True` detiene el
cálculo), `model.addProbe('centro', 'T', point=(0.5, 0.5))` registra un valor (`model.probe_values`), y
`model.solve(checkpoint='caso.npz')` guarda puntos de control del transitorio que `model.solve(resume='caso.npz')` continúa.

Materiales: `material.from_file('POLYFORT_FPP30GFC_K1079')` lee un JSON de la biblioteca (`Source/data/materials/`, ampliable con la
variable de entorno `FEMSIM_MATERIALS`) o de una ruta, y da las propiedades y las leyes (`mat.viscosity_law`, `mat.pvt`,
`mat.kinetics`) listas para el modelo; `mat.save(ruta)` escribe uno propio. Formato en la cabecera de `Source/Material.py`.

Línea de órdenes: `python -m femsim examples/casos/dado_rendija.toml` resuelve un caso descrito en TOML (tipo, material, geometría,
proceso, salidas y, opcionalmente, un `[sweep]` con listas de valores). `--set proceso.clave=valor` cambia un valor, `--jobs 4` reparte
el barrido en procesos, `--dry-run` solo comprueba el archivo. Tipos: `slit_die` (dado de rendija), `capillary_rheometer` (reómetro capilar con correcciones de Bagley y Rabinowitsch) e `injection`
(llenado de una placa: isócronas, presión de entrada, fuerza de cierre). Detrás hay clases finas, usables directamente desde Python:
`SlitDie`, `CapillaryRheometer`, `InjectionCase` (`Source/Applications.py`). Ejemplos en `examples/casos/`; formato y cómo añadir tipos
en la cabecera de `Source/Cases.py`.

Posprocesado: un modelo resuelto trae `model.post` (y `InjectionCase`/`HeleShawFilling` también: `case.post`), sin escribir código de gráficos:

```python
model.post.summary()                      # mín, máx y media de cada campo
model.post.plot('T')                      # 1D curva, 2D contorno (también axisimétrico), 3D con pyvista; vectores por su magnitud
model.post.plot('vorticity')              # vorticidad, divergencia y cizalla se derivan de la velocidad si el modelo no las guarda
model.post.flow()                         # velocidad con líneas de corriente, presión, cizalla, viscosidad y vorticidad
model.post.animate('T', 'T.gif')          # GIF (MP4 con imageio-ffmpeg) con la escala de color fija
model.post.history('T', (0.1, 0.05))      # evolución en un punto; también sample, line (perfil sobre un segmento)
model.post.integrate('T'); model.post.flux('u', 'salida')   # integrales, medias y caudal por una frontera (2 pi en axisimétrico)
case.post.injection()                     # isocronas, presión, T, capa congelada, presión de entrada y fuerza de cierre
case.post.animate_filling('llenado.gif')  # avance del frente de fundido
model.post.report('informe.html')         # informe HTML con las secciones que la física necesita
```

`output.report = true` en un caso escribe `<nombre>_report.html` con ese mismo informe (parámetros, resultados, campos, flujo o isócronas,
convergencia, sondas). Para mallas 3D y superficies, `pip install femsim[view]` instala pyvista; `pip install femsim[video]` añade el MP4.
Sin pyvista, `exportVTK` sigue sirviendo para ParaView. Diseño y estado: `docs/PLAN_POSPROCESADO.md`.

> Documentación detallada:
> - [docs/ARQUITECTURA.md](docs/ARQUITECTURA.md): cómo está organizado el código y cómo extenderlo.
> - [docs/ESTADO.md](docs/ESTADO.md): qué funciona, qué está validado, limitaciones y próximos pasos.

## Estado actual

| Área | Estado |
|---|---|
| Calor 1D estacionario, lineal | Operativo, vectorizado, validado con soluciones analíticas |
| Calor 1D no lineal (radiación, Newton-Raphson con line search) | Operativo |
| Calor 1D transitorio (θ-método, paso fijo) | Operativo |
| Calor 2D estacionario lineal (Q4, BC en aristas) | Operativo, validado con soluciones manufacturadas (orden 2) |
| Transporte de especies 1D y 2D (`mt`): difusión, convección, varias reacciones acopladas, BC en nodos y aristas | Operativo sobre la base multifísica, validado con soluciones analíticas y manufacturadas |
| Calor 2D no lineal (radiación y convección `h(T)` en aristas, Newton con line search) | Operativo, validado frente a 1D y por balance de energía |
| Calor 2D transitorio (θ-método, también con BC no lineales) | Operativo, validado con soluciones analíticas, orden temporal y conservación de energía |
| Conductividad dependiente de la temperatura `k(T)` (1D y 2D, estacionario y transitorio) | Operativo, validado con la solución exacta de Kirchhoff y una solución manufacturada |
| Calor + especies acopladas (`Model(psc=[ht, mt])`): Arrhenius con la T del campo y calor de reacción `dH` | Operativo, validado con una EDO independiente, invariantes exactos y jacobiano cruzado |
| Coeficientes de difusión que dependen de otros campos: `k(T)`, `k(c)`, `D(T)`, `D(c)` (`depends_on`) | Operativo, validado con soluciones exactas, convergencia de segundo orden y jacobiano |
| Convección con velocidad compartida entre físicas y estabilización SUPG (1D, 2D) | Operativo, nodalmente exacto en 1D a Pe alto y de segundo orden con fuente |
| Triángulos T3 y mallas de gmsh (geometría no rectangular, grupos físicos con nombre) | Operativo: parche exacto, orden 2, anillo frente a solución logarítmica |
| Importar geometrías CAD y de malla (`Source/Pre_processing/CAD.py`, `Mesh.from_cad`): STEP, IGES, BREP, STL y mallas de gmsh (.msh, .vtk, .inp, .unv, .med…), mallado con gmsh (tet4/tet10, superficie, T3/Q4), grupos por selector, etiquetas o tags, tamaño local, ensamblajes conformes, `scale` de unidades | Operativo: STEP/IGES/BREP dan el mismo sólido (volumen a 2 %), IGES suelto se cose a sólido, STL se remalla y se cierra, interfaz compartida sin nodos duplicados. Formatos propietarios (.sldprt, .catpart, .x_t…): exportar a STEP |
| Solvers iterativos (CG, BiCGSTAB, GMRES) con AMG (pyamg), iLU o Jacobi sobre el sistema reducido; reutilización de factorizaciones | Operativo: AMG con iteraciones casi independientes de la malla |
| Exportación a ParaView (`.vtu` y series `.pvd`) | Operativo; XDMF no implementado |
| Base de fluidos (Etapa 9): campos vectoriales, operadores viscoso y divergencia, leyes con gradientes `f(u, ∇u)`, Dirichlet por componente, tracciones, VTK vectorial | Operativo: MMS vectorial de orden 2, jacobiano frente a diferencias finitas, ley de potencia en canal |
| Flujo de Darcy (`darcy`): permeabilidad escalar, función o tensor, gravedad, fuente, almacenamiento; velocidad hacia la convección de `ht`/`mt` | Operativo, exacto en 1D y 2D, hidrostática, inyección |
| Flujo reptante (Stokes, `ff`): velocidad y presión de igual orden (Q4/T3) con PSPG y esfuerzo viscoso recuperado; no deslizamiento, entrada, salida, simetría, tracción; transitorio | Operativo: Poiseuille nodalmente exacto (Q4), solución exacta (u orden 2, p orden 1–1.5), cavidad frente a la referencia, arranque frente a la serie de Fourier |
| Taylor–Hood (Q2/Q1, P2/P1) en mallas cuadráticas (`generate2DMesh(..., order=2)`, `gmsh.model.mesh.setOrder(2)`) con `ff` | Operativo: u orden 3, p orden 2; Poiseuille y Hagen–Poiseuille exactos, también en el eje; Schäfer–Turek 2D-1 dentro de los rangos publicados; SUPG opcional para Re alto (robustez, no precisión); SA, especies y calor con SUPG en Q9/T6 |
| Tiempo y escala: condiciones con f(t) (`setBCTime`), BDF2 adaptativo (`adaptiveTol`, `adaptiveMaxStep`), GMRES con bloques (`Preconditioners.SaddlePoint`) | Operativo: pared oscilante y Womersley de orden 2; pasos ∝ tol^(−1/3); 3.15 millones de incógnitas en Stokes; los bloques admiten más campos (ILU), con iteraciones que crecen con la malla |
| Cross–WLF con presión (`D3`) y materiales por región (`Model.region_field`) | Operativo: rendija larga a 1.6e-4 de la lubricación; pared compuesta y Couette de dos capas exactos |
| Viscoelástico multimodo (`Model(psc=[ff, ve])`, Oldroyd-B y Giesekus, raíz de la conformación, DEVSS-G, plano y axisimétrico, malla cuadrática) | Operativo con límites: cilindro en canal a 0.05 % de la literatura hasta Wi = 0.9; contracción 4:1 a ≤ 0.33 % de Alves et al. 2003 en X_R y u máx. hasta Wi = 2 (la malla fina no pasa de 2.4; la intermedia llega a 4.5, a 7 %); solución manufacturada de orden 2; reómetro multimodo hasta 618 s⁻¹ con difusión local, con la elasticidad multiplicando la pérdida de entrada por 1.48 (espectro ilustrativo, sin validar con experimentos). Hinchamiento con `FreeSurface` |
| Ajuste de parámetros (`Source/Physics/Fitting.py`): Cross–WLF, factores a_T y WLF/Arrhenius, espectro de Maxwell, α de Giesekus o ε de PTT | Validado con datos sintéticos (exactos y con dispersión); sin datos de un material real todavía |
| Viscoelástico no isotermo (`ve.setTemperatureShift`, `ve.setViscousHeating`): λ y μ_p desplazados con WLF o Arrhenius, calentamiento por el esfuerzo polimérico | Operativo: límite isotermo exacto, Couette calentado de orden 2 frente a `solve_bvp`, tangente; reómetro capilar no isotermo |
| Superficie libre estacionaria (`Source/Physics/FreeSurface.py`): hinchamiento del extrudado por el método de la línea de corriente, con cualquier fluido del código, plano o axisimétrico | Operativo: newtoniano plano 1.188 (literatura 1.184–1.200) y axisimétrico 1.129 (≈ 1.127); Giesekus hasta Wi = 3 con la tendencia publicada; sin tensión superficial |
| Flujo compresible (`ff.setDensityLaw`) con la ecuación de estado de Tait de dos dominios (`Rheology.TaitPVT`) y su ajuste a datos pvT (`Fitting.fit_tait`) | Operativo en el plano: canal frente a lubricación, empaque frente a la difusión de presión, calentamiento por compresión; Tait ajustado a medidas de un PP con fibra con 0.036 % de error |
| Llenado de molde Hele-Shaw 2.5D (`Source/Physics/HeleShaw.py`): fluidez del espesor para cualquier ley de viscosidad, frente por volúmenes de control | Etapa 1, isoterma: tira y disco frente a sus soluciones exactas (masa a 1e-14, presión de entrada de orden 1); etapa 2, no isoterma (`setThermal`): temperatura en el espesor, calentamiento viscoso, capa congelada y tiro corto; Graetz, placa que se enfría y balance de energía exacto; ejemplo de la curva U con POLYFORT (`examples/Example_Filling_NonIsothermal.py`); etapa 3, empaque (`setDensity`, `pack`): Tait de dos dominios, masa por nodo exacta, contracción volumétrica (`examples/Example_Packing_HeleShaw.py`); llenado compresible con cambio V/P y calentamiento por compresión β T Dp/Dt; cristalización (Nakamura / Hoffman–Lauritzen, calor latente, no flujo por cristalinidad, pvT con X, `examples/Example_Crystallization_HeleShaw.py`) |
| Deslizamiento en pared (`ff.addBC_SlipLawEdges`: Navier, potencia, umbral) y PTT (`ve.setModes(..., 'ptt-linear')`) | Operativo: Poiseuille exacto, Mooney recupera la velocidad dada; PTT frente a `solve_ivp`; reómetro hasta 1583 s⁻¹ con PTT en malla gruesa |
| Navier–Stokes estacionario (`ff.setInertia(True)`): convección con Newton o Picard, SUPG/PSPG/LSIC sobre el residuo completo; grad-div opcional (`ff.setGradDiv`) para acercar div(u) a cero | Operativo: Kovasznay (orden 2 en u y p), cavidad Re = 100 frente a Ghia et al., Newton en 5–7 iteraciones; grad-div consistente (extensión exacta), con costo en precisión medido |
| Fluidos no newtonianos (`ff.setViscosityLaw`): ley de potencia, Carreau–Yasuda, Cross, Cross–WLF, Bingham y Herschel–Bulkley regularizados, desplazamiento de Arrhenius | Operativo: perfiles analíticos de ley de potencia (orden 2) y Bingham (tapón), jacobiano exacto con dμ/dγ̇ y dμ/dT |
| Acoplamiento flujo–calor (`Model(psc=[ff, ht])`, `setVelocity('u')`, `setViscousHeating`): convección por la velocidad calculada con SUPG, disipación viscosa, μ(T) | Operativo: Brinkman exacto, μ(T) en Couette, equivalencia con velocidad prescrita, jacobiano acoplado completo |
| Axisimétrico r-z (`Model(axisymmetric=True)`): calor, especies, Darcy y flujo (términos de aro en deformación, divergencia y esfuerzo) | Operativo: conducción radial, Hagen–Poiseuille, extensión uniaxial exacta, ley de potencia en tubo, jacobiano acoplado |
| Transitorio no lineal (`solverConfiguration(timeScheme='BDF2')` o θ): Newton en cada paso, estabilización con el residuo discreto en el tiempo, presión implícita; fuerzas por reacciones (`ff.boundaryForce`) | Operativo: Taylor–Green (BDF2 orden 2, Euler orden 1), arranque frente a la serie de Fourier, límite estacionario exacto, cilindro de Schäfer–Turek |
| Convección natural (`ff.setBoussinesq`, térmica y solutal) y especies arrastradas por el flujo; flujos de contorno por reacciones (`boundaryFlux`, Nusselt) | Operativo: cavidad de de Vahl Davis Ra = 1e3–1e6 (Nusselt < 0.2 %), estratificación estable en reposo, especies = calor con Le = 1 |
| Turbulencia RANS Spalart–Allmaras (`Model(psc=[ff, sa])`, SA-neg, distancia geométrica a la pared, sin funciones de pared) | Operativo: canal Re_τ = 180–590 (U_c⁺ a 1–2 % de la DNS, ley de pared), límite laminar, jacobiano acoplado |
| Turbulencia k-ω SST (`Model(psc=[ff, sst])`, variable ln ω, requiere `globalization='pseudo-transient'`) | Parcial: canal Re_τ = 180–590 (U_c⁺ a 2.5–4.3 % de la DNS, igual que un resolvedor 1D independiente, ley de pared); placa plana en Q4 (C_f −11 a −6 %); escalón de Driver–Seegmiller en Q4 (x_r/H 6.40, experimento 6.26 ± 0.10). En Q9/T6, solo el canal |
| 3D, fase 0 (`docs/PLAN_3D.md`): tetraedros y hexaedros lineales y cuadráticos (tet4, tet10, hex8, hex27), `Mesh.generate3DMesh`, gmsh 3D con grupos de caras, normales de cara, VTK 3D binario | Base validada (Poisson de orden 2 y 3, parche, normales en cubo y esfera) |
| 3D, fase 1: calor (`ht`), especies (`mt`) y Darcy en tetraedros y hexaedros, con condiciones en caras (`addBC_*Edges(mesh.boundary_faces(...))`) | Operativo: soluciones manufacturadas de orden 2 y 3, enfriamiento de un cubo frente a la serie de Fourier, SUPG nodalmente exacto en hexaedros (no monótono en tetraedros), Darcy anisótropo exacto; `Method=auto` usa CG + AMG desde 10 000 incógnitas en 3D. Flujo, viscoelástico y turbulencia en 3D: pendientes |
| 3D, fase 2: Stokes y Navier–Stokes (`ff`) con Taylor–Hood P2/P1 (tet10) y Q2/Q1 (hex27) o igual orden con PSPG (tet4, hex8) | Operativo: Poiseuille exacto, conducto rectangular frente a su serie (orden 3 / 2), tubería en tet10 curvos igual al modelo axisimétrico, Navier–Stokes de Ethier–Steinman (u orden 3, p orden 2); Navier–Stokes transitorio (BDF2, orden 2.5 en Ethier–Steinman) y SUPG/PSPG de Taylor–Hood; GMRES con bloques en 3D (iteraciones casi constantes en Stokes, crecientes con la convección), elegido por `Method=auto` desde 120 000 incógnitas. Fluidos de polímeros en 3D en la fila siguiente |
| 3D, fase 6: llenado de piezas 3D con Hele-Shaw sobre la superficie media (`Mesh.from_gmsh_model(surface=True)`, placas plegadas y uniones en T, espesor por zona) | Operativo: una tira plegada llena exactamente como la plana (también no isoterma y con empaque), la unión en T reparte el fundido como la solución exacta; ejemplo de una caja con nervio (`examples/Example_Filling_Box_3D.py`). Sin flujo a través del espesor |
| Cabezal plano (película/lámina) con distribuidor tipo percha (`Source/Physics/FlatDie.py`: `CoatHanger`, `FlatDie`): Hele-Shaw en la planta más colector de tubos 1D, reparto en la salida, presión, fuerza de separación y residencia | Operativo con límites: diseño de Winter–Fritz uniforme a ±0.5 % en ley de potencia, cabezal en T newtoniano frente a lubricación (0.2 % lejos del centro), gradiente del labio igual al FEM 2D (0.07 %); sin validar con experimentos ni 3D; isotermo, sin elasticidad ni flexión del cabezal |
| Inyección, fase 0 (`docs/PLAN_INYECCION.md`): llenado Hele-Shaw por lotes del frente (`fill(batch=0.1)`), ensamblaje de patrón fijo, temperatura con BiCGSTAB | Operativo: la caja de 1850 nodos de `examples/Example_Filling_Box_3D.py` pasa de 29 min a 83 s con la misma presión (+0.07 %), masa y energía exactas; `batch=0` reproduce el resultado anterior. El llenado compresible y el empaque siguen nodo a nodo |
| Inyección, fase 1: piezas desde CAD (STEP) como doble superficie (`DualDomain.from_step`, `HeleShawFilling.from_dual_domain`): pieles, bordes y espesor por rayos, enlaces entre pieles | Operativo: espesor exacto en placas y nervios, tira sólida con la presión exacta y la masa a 1e-13, la caja de `examples/Example_Filling_Box_STEP.py` llena como su superficie media (presión −3 %). Solo llenado incompresible; entradas como aristas del contorno |
| Inyección, fase 2: sistema de alimentación (`RunnerSystem`, `HeleShawFilling.addRunners`): bebedero, canales y entradas como tubos circulares, moldes de varias cavidades | Operativo con canal caliente: fluidez del tubo exacta, molde de familia igual al balance de caudales (0.6 %), equilibrado por el diámetro de una rama (`examples/Example_Family_Mold.py`). Sin canal frío ni empaque a través de la red |
| 3D, fase 5: turbulencia (SA y k-ω SST) con distancia a la pared a caras | Operativo: canal Re_τ = 180 en 3D igual al 2D (U_c⁺ 18.49 con SA y 17.65 con SST, DNS 18.3), tangente 3D acoplada, conducto cuadrado sin flujo secundario (modelo lineal de viscosidad turbulenta) y con las reacciones de pared iguales a la fuerza de volumen |
| 3D, fase 4: viscoelástico (`ve`) con la raíz de la conformación de 6 componentes y DEVSS-G de 9, en hex27 y tet10 | Operativo: flujos homogéneos 3D frente a `solve_ivp` (orden 2), Couette y canal 3D iguales al 2D (también no isotermo, con difusión artificial y con varios modos PTT), conducto rectangular con Oldroyd-B rectilíneo y el flujo secundario de Giesekus; tangente 3D completa; solver de bloques con los campos viscoelásticos; contracción cuadrada 4:1 como estudio de coste (149 k incógnitas, 10 min) |
| 3D, fase 3: fluidos de polímeros (leyes de viscosidad, Cross–WLF con presión, calentamiento viscoso, compresible con Tait, deslizamiento de Navier y de potencia) | Operativo: el mismo canal en 2D y en 3D coincide a 1e-11 en todas las físicas; tangente 3D completa frente a diferencias finitas; dado rectangular ancho → placas paralelas (newtoniano a la serie); el deslizamiento en 3D es isótropo en la pared. Las soluciones de PARDISO comprueban su residuo: refinan y, si siguen mal, refactorizan sin el emparejamiento ponderado |
| `rho Cp(T)`, elementos de orden superior a 2 | No implementado |

## Requisitos

Las versiones son las que usa el entorno `.venv` del proyecto (ver `requirements.txt`):

- Python 3.13
- numpy, scipy, matplotlib
- jax y jaxlib (solo para las leyes puntuales no lineales: reacciones, `h(T)` de radiación, ...)
- pypardiso (solver directo PARDISO). Es obligatorio: `Source/Simulation/DirectSolver.py` lo importa al cargar el módulo.
- pyamg (precondicionador AMG, opcional)
- gmsh (importar mallas y construir geometrías; opcional si solo se usan las mallas internas)

Instalación en Windows (PowerShell):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Uso rápido

### Problema 1D

```python
from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.HeatTransfer import ht
from Source.enums import ElementType, ShapeFunctionType, StudyType, ProblemType, SolverType, DirectSolvers

mesh = Mesh()
mesh.Generate_Mesh(1, 2.0, 10, ElementType.line)          # longitud 2 m, 10 elementos
mesh.setElementShapeFunction(ShapeFunctionType.linear)

model = Model(name='barra', dim=1, mesh=mesh, mat=material('Acero', k=1, rho=1, Cp=1), psc=ht)
model.physics.addBC_Temperature(id=0, T=60)                # Dirichlet en el nodo 0
model.physics.addBC_Convection(id=10, h_c=5, T_ext=20)     # Newton en el nodo 10
model.physics.initField('T', 40.0)

model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear,
                          Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
model.solve()
print(model.sol['T'])
model.postProcess()
```

Para el caso no lineal, use `Type=ProblemType.nonlinear` y `model.physics.addBC_Radiation(id, epsilon, T_ext)`
(temperaturas en °C; la radiación se calcula internamente en Kelvin).
Para transitorio, use `Study=StudyType.transient` con `timeDisc` (1 = Euler implícito, 0.5 = Crank-Nicolson),
`timeStep` y `totalTime`. Ver `Simulation_time_dependent.py`.

Para una conductividad que dependa de la temperatura use `model.physics.setConductivityLaw(lambda T: 2.0 * (1 + 0.01 * T))`
(escrita con `jax.numpy`, porque se deriva automáticamente) y `ProblemType.nonlinear`.

El θ-método usa un paso fijo. Euler implícito (θ = 1) es robusto y de primer orden; Crank-Nicolson (θ = 0.5) es de
segundo orden pero no es L-estable: con estados iniciales discontinuos y pasos grandes los modos rígidos oscilan
durante bastante tiempo (use un paso menor o Euler). Con BC no lineales, cada paso se linealiza con Newton al inicio
del paso. El estado inicial puede ser un número o una función de las coordenadas: `initField('T', lambda x, y: ...)`.

### Solvers y salida

```python
model.solverConfiguration(Method=SolverType.iterative, Solver=IterativeSolvers.CG,
                          prec=Preconditioners.AMG, tol=1e-10)      # AMG necesita pyamg
model.solve()
model.solver_iterations                                              # iteraciones de cada solve lineal
model.exportVTK('resultados/placa')                                  # placa.vtu; transitorio: placa_0000.vtu... + placa.pvd (every=n)
```

Los solvers iterativos eliminan antes los nodos con Dirichlet (el sistema reducido es simétrico en difusión, lo que permite CG y AMG). Un sistema lineal se factoriza una vez, también entre llamadas sucesivas a `solve()` mientras la matriz no cambie.

### Triángulos y mallas de gmsh

```python
mesh = Mesh(); mesh.generate2DMesh((2.0, 1.0), (20, 10), ElementType.triangle)   # T3 estructurados, sin gmsh
mesh = Mesh.read_msh('pieza.msh')            # archivo de gmsh (T3 o Q4)
mesh = Mesh.from_gmsh_model()                # modelo de gmsh abierto y ya mallado
physics.addBC_TemperatureEdges(mesh.boundary_edges('inner'), 100.0)     # grupo físico de dimensión 1, por nombre
```

La malla debe tener un solo tipo de elemento de su dimensión. Ver `examples/Example_Gmsh_Geometry.py`.

### Mallas 3D

```python
mesh = Mesh(); mesh.generate3DMesh((1.0, 0.5, 0.2), (10, 5, 2), ElementType.hexahedron)            # hex8
mesh = Mesh(); mesh.generate3DMesh((1.0, 0.5, 0.2), (10, 5, 2), ElementType.tetrahedron, order=2)  # tet10
mesh = Mesh.from_gmsh_model()                # tras gmsh.model.mesh.generate(3) (y setOrder(2) para tet10/hex27)
caras = mesh.boundary_faces(lambda x, y, z: z > 0.2 - 1e-12)   # o el nombre de un grupo físico de dimensión 2
```

Calor, especies, Darcy, flujo newtoniano y fluidos de polímeros (no newtonianos, térmicos, compresibles, con deslizamiento) funcionan en
3D con las mismas llamadas que en 2D (las condiciones `...Edges` reciben caras), y el viscoelástico también (el gradiente de entrada de
`addBC_InflowEdges` es 3 × 3); la turbulencia (SA, SST) también, con `setWalls(mesh.boundary_faces(...))`. Los resultados se ven en ParaView
(`write_vtu`, binario por omisión en 3D). En 3D conviene `Method='auto'`: PARDISO necesita ~18 KB por nodo en calor y se queda en unos 10⁵–10⁶ incógnitas de flujo; CG + AMG y
GMRES con `Preconditioners.SaddlePoint` usan 5 a 15 veces menos memoria.

### Calor y especies acopladas

Varias físicas pueden resolverse juntas en un modelo: comparten malla y campos, y un término de una puede depender de
los campos de la otra.

```python
model = Model(name='reactor', dim=1, mesh=mesh, mat=material('Medio', k=2, rho=5, Cp=1), psc=[ht, mt])
heat, mass = model.physics.heat, model.physics.mass          # cada física, por nombre

for especie in ('A', 'C'):
    mass.setChemSpecies(especie, especie)
    mass.setDiffusivity(especie, 1.0)
# T='T': la velocidad de reacción usa la temperatura del campo (en °C); dH < 0: exotérmica [J/mol]
mass.addReaction({'A': -1, 'C': 1}, k0=3e4, E_R=2000.0, T='T', order={'A': 1}, dH=-40.0)

model.physics.addBC_Temperature(0, 25.0)                      # los métodos de cada parte se delegan
model.physics.addBC_Concentration(0, 'A', 1.0)
heat.Convection = False                                       # los atributos se asignan en la parte
```

Una sola velocidad para todas las físicas, con estabilización para números de Péclet altos:

```python
model.physics.setVelocity([1.0, 0.0])     # número en 1D, vector o función de (x, y) en 2D; activa la convección en todas las partes
model.physics.setStabilization('SUPG')    # None para Galerkin puro
```

Los coeficientes pueden depender de cualquier campo del modelo (funciones de `jax.numpy`, con `depends_on` en el orden de los argumentos):

```python
heat.setConductivityLaw(lambda T, A: 2.0 * (1 + 0.5 * A), depends_on=('T', 'A'))          # k(c)
mass.setDiffusivity('A', lambda T: 1e-3 * jnp.exp(0.02 * T), depends_on=('T',))          # D(T)
```

Con `T` numérico (Kelvin) la reacción es isotérmica y no depende del calor. Con campo de temperatura puede haber varios
estados estacionarios (ignición): si Newton no converge o cae en otra rama, marche en el tiempo hasta el estacionario y
use ese estado como inicial. Ver `examples/Example_Reactive_Heat.py`.

### Problema 2D

```python
from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.HeatTransfer import ht
from Source.enums import ElementType, StudyType, ProblemType, SolverType, DirectSolvers

mesh = Mesh()
mesh.generate2DMesh((1.0, 1.0), (16, 16), ElementType.quadrilateral)   # 1 m x 1 m, 16 x 16 elementos Q4

model = Model(name='placa', dim=2, mesh=mesh, mat=material('Acero', k=1, rho=1, Cp=1), psc=ht)
model.physics.Convection = False
model.physics.F_const = lambda x, y: 0.0                               # fuente Q(x, y), opcional

izquierda = mesh.boundary_edges(lambda x, y: x < 1e-12)
derecha = mesh.boundary_edges(lambda x, y: x > 1 - 1e-12)
model.physics.addBC_TemperatureEdges(izquierda, 100.0)                  # Dirichlet en aristas
model.physics.addBC_ConvectionEdges(derecha, h_c=5.0, T_ext=20.0)      # Newton en aristas
# Radiación (no lineal): model.physics.addBC_RadiationEdges(derecha, epsilon=0.8, T_ext=20.0)

model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear,
                          Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
model.solve()
model.postProcess2D()
```

Las aristas se seleccionan con un predicado sobre su punto medio: `mesh.boundary_edges(lambda x, y: ...)`.

## Ejemplos

| Archivo | Qué muestra |
|---|---|
| `Simulation.py` | Barra 1D no lineal con Dirichlet, convección y radiación |
| `Simulation_time_dependent.py` | Barra 1D transitoria |
| `examples/Example_2D_Poisson.py` | Poisson 2D con solución exacta, tabla de convergencia y gráficos |
| `examples/Example_2D_Transient.py` | Placa 2D con punto caliente, radiación y convección: transitorio no lineal, convergencia en el tiempo y gráficos |
| `examples/Example_Reactive_Heat.py` | Reacción exotérmica acoplada con el calor: verificación frente a una EDO, barrido del calor de reacción y arranque transitorio |
| `examples/Ejemplo_Fisicas_Acopladas.ipynb` | **Cuaderno guiado** del caso reactivo: monta el modelo paso a paso, explica cada función y parámetro, muestra qué ocurre dentro del solver (geometría, DOF, jacobiano, Newton), los resultados, la verificación y el transitorio |
| `examples/Ejemplo_Monitores_Sondas_Checkpoints.ipynb` | **Cuaderno guiado** de los monitores (`on_iteration`, `on_step`), las sondas y los puntos de control: tabla de convergencia de Newton, parada desde fuera, interrupción y reanudación de un transitorio con el mismo resultado |
| `2DFEM.py` | Generación de malla 2D (referencia de numeración) |
| `examples/Example_Solver_Scaling.py` | Poisson 2D hasta 160 mil incógnitas: PARDISO frente a CG y CG+AMG, factorización reutilizada y exportación a ParaView |
| `examples/Example_Gmsh_Geometry.py` | Cuarto de anillo (convergencia frente a la solución logarítmica) y placa con orificio, con mallas T3 de gmsh |
| `examples/Example_Darcy_Transport.py` | Darcy en un medio con una inclusión de baja permeabilidad, conservación del caudal y pluma de un trazador arrastrada por la velocidad de Darcy |
| `examples/Example_Stokes_Contraction.py` | Contracción plana 4:1 (entrada a un dado) en flujo reptante: conservación del caudal, pérdida de presión de entrada y corrección de Couette en tres mallas, vórtice de esquina |
| `examples/Example_Viscoelastic_Contraction.py` | Contracción 4:1 de un fluido viscoelástico: corrección de Couette, vórtice de esquina y estimación de Tanner frente a De |
| `examples/Example_Fit_Rheology.py` | Ajuste a datos de reómetro (CSV de viscosidad y oscilatorio, o sintéticos): curva maestra y WLF, espectro, α de Giesekus y Cross–WLF, con las líneas listas para el modelo |
| `examples/Example_Viscoelastic_NonIsothermal.py` | El reómetro capilar con calor: desplazamiento de Arrhenius y calentamiento, frente al isotermo (caída, Bagley, aumento de T) |
| `examples/Example_Die_Swell.py` | Hinchamiento del extrudado a la salida de un dado plano: newtoniano y Giesekus con continuación en Wi |
| `examples/Ejemplo_Hinchamiento_Extrudado.ipynb` | Cuaderno explicativo del hinchamiento: método, perfiles de velocidad, forma de la superficie, B frente a Wi y relajación de N1 |
| `examples/Ejemplo_Malla_Movil_Superficie_Libre.ipynb` | Cuaderno de malla móvil: movimiento de malla con pasos automáticos, presión de Laplace, gota de Rayleigh animada, onda con gravedad, gota sobre una pared con ángulo de contacto y remallado con transferencia de campos |
| `examples/Ejemplo_Extrusion_Soplado.ipynb` | Cuaderno de la cadena completa de extrusión-soplado: hinchamiento en el dado anular, parison con espesor programado y descuelgue, paso a la membrana, soplado con el gas de la línea en un molde de botella (animación `examples/soplado_botella.gif`), adherencia, distribución de espesor, orden de contacto, enfriamiento, corrección iterativa de la programación del espesor y la botella en 3D con pellizco y soplado (animación `examples/soplado_botella_3d.gif`; unos 10 min) |
| `examples/Example_Packing.py` | Empaque de una cavidad con un fundido compresible: presión que entra y masa añadida, con pvT y viscosidad ajustadas a medidas |
| `examples/Example_Viscoelastic_Rheometer.py` | Reómetro capilar con 4 modos Giesekus frente a un fluido inelástico de igual viscosidad: cuánto aporta la elasticidad a la pérdida de entrada |
| `examples/Example_NavierStokes_Cavity.py` | Cavidad con tapa móvil a Re = 100, 400 y 1000 con continuación en Re; perfil central frente a Ghia et al. y líneas de corriente |
| `examples/Example_Polymer_Slit_Die.py` | Fundido de polímero en un dado de rendija: Cross–WLF, calentamiento viscoso y acoplamiento térmico; perfil de velocidad, temperatura, balance de energía y curva caudal–presión |
| `examples/Example_Capillary_Rheometer.py` | Reómetro capilar simulado (axisimétrico, Cross): tasa de corte aparente, esfuerzo en pared, pérdida de entrada (Bagley), corrección de Rabinowitsch; recupera la curva de viscosidad del modelo |
| `examples/Ejemplo_Extrusion_Pelicula_Plana_PP.ipynb` | **Cuaderno de aplicación** de película plana de PP: reología, diseño del cabezal tipo percha y su verificación por FEM, robustez (caudal, resina, tolerancias, labio flexible), labio con disipación viscosa, estirado en el entrehierro (modelo 1D del cuaderno) y rodillo enfriador |
| `examples/Example_Cylinder_Vortex_Shedding.py` | Desprendimiento de vórtices detrás de un cilindro (Schäfer–Turek 2D-2, Re = 100): Navier–Stokes transitorio con BDF2, C_D, C_L y Strouhal frente a la referencia (varios minutos) |
| `examples/Example_Natural_Convection.py` | Cavidad calentada lateralmente (de Vahl Davis), Ra = 1e3–1e6 con continuación: Nusselt, velocidades máximas frente a la referencia, isotermas y líneas de corriente |
| `examples/Example_Turbulent_Channel.py` | Canal turbulento con Spalart–Allmaras a Re_τ = 180, 395 y 590: u⁺(y⁺) frente a la ley de pared, U_c⁺ frente a la DNS, C_f frente a Dean, viscosidad turbulenta |
| `readMesh.py` | Lectura de información de un archivo `.msh` con gmsh |

Algunos ejemplos abren ventanas de Matplotlib (`plt.show()`). Para ejecutarlos sin ventanas use `MPLBACKEND=Agg`.

## Pruebas

Para correr todas las suites de una vez (devuelve código de salida distinto de cero si alguna falla):

```bash
python run_tests.py
```

Cada archivo de `Test/` también se ejecuta directamente y es compatible con pytest:

```bash
python Test/test_analytic.py       # 1D: soluciones analíticas (5 pruebas)
python Test/test_vectorized.py     # calor: matrices, masa, residuo, tangente y transitorio frente a referencias (6)
python Test/test_solvers.py        # Newton con line search y transitorio θ-método (4)
python Test/test_2d_poisson.py     # 2D: topología, parche, BC en aristas, convección y convergencia (6)
python Test/test_foundation.py     # elementos, facetas, DOF, operadores y leyes puntuales (11)
python Test/test_species.py        # especies: analíticas 1D, conservación, jacobiano, 2D manufacturada (8)
python Test/test_nonlinear_transient.py  # 2D: radiación, Newton, transitorio, orden temporal y energía (9)
python Test/test_nonlinear_diffusion.py  # k(T): Kirchhoff exacta, manufacturada 2D, jacobiano, transitorio (8)
python Test/test_coupling.py       # calor + especies: EDO adiabática, conservación, invariantes, jacobiano cruzado, API (12)
python Test/test_multifield_diffusion.py  # D(c), D(T), k(c): soluciones exactas, jacobiano, conservación, errores (8)
python Test/test_solver_scaling_output.py # AMG, solvers iterativos, reutilización de factorización y salida VTK (10)
python Test/test_triangles_gmsh.py        # triángulos T3 y gmsh: parche, manufacturada, anillo, grupos, Q4 de gmsh (10)
python Test/test_convection_supg.py       # velocidad compartida y SUPG: exactitud 1D, 2D = 1D, manufacturada, transitorio (9)
python Test/test_fluids_foundation.py     # Etapa 9: operadores vectoriales, leyes con gradientes, ley de potencia, Darcy (11)
python Test/test_stokes.py                # Etapa 10: Stokes con PSPG: parche, Poiseuille, solución exacta, cavidad, simetría, arranque (8)
python Test/test_taylor_hood.py           # Etapa 17: Taylor-Hood: elementos, soluciones exactas, Kovasznay, Ghia, Schafer-Turek, contraccion, tangente (16)
python Test/test_time_and_scale.py        # Etapa 17: condiciones en el tiempo, paso adaptativo, Crank-Nicolson, distancia, tuberia, bloques (14)
python Test/test_regions_pressure.py      # Etapa 17: Cross-WLF con presion, materiales por region (7)
python Test/test_viscoelastic.py          # Etapa 17: raiz de la conformacion, cortes, transitorio, espectro, cilindro, contraccion, reometro (22)
python Test/test_slip_ptt.py              # Etapa 17: deslizamiento en pared, Mooney, PTT (11)
python Test/test_quadratic_gaps.py        # Etapa 17: SUPG en cuadraticos, turbulencia y especies en Q9/T6, placa SST, bloques, graficos, paso adaptativo (14)
python Test/test_navier_stokes.py         # Etapa 11: Navier–Stokes: tangente, Kovasznay, cavidad frente a Ghia, canal, límite de Stokes, Picard (8)
python Test/test_non_newtonian.py         # Etapa 12: leyes de viscosidad, ley de potencia, Bingham, Brinkman, μ(T), convección acoplada, jacobiano (8)
python Test/test_axisymmetric.py          # Etapa 13: medidas r-z, conducción radial, Hagen–Poiseuille, extensión uniaxial, tubo de ley de potencia, jacobiano (6)
python Test/test_transient_flow.py        # Etapa 14: Taylor–Green, arranque, límite estacionario, tangente con dt, calor transitorio, fuerzas (7)
python Test/test_buoyancy.py              # Etapa 15: de Vahl Davis, estratificación estable, especies y flotación solutal, tangente, flujo de calor (5)
python Test/test_3d_foundation.py        # 3D fase 0: tet4/tet10/hex8/hex27, cuadratura, caras, cajas, parche, Poisson, normales, gmsh, VTK (13)
python Test/test_3d_scalars.py           # 3D fase 1: calor, especies y Darcy: parche, manufacturadas, serie del cubo, SUPG, solver automatico (9)
python Test/test_hele_shaw_surface.py    # 3D fase 6: superficies, tira plegada = plana (isoterma, termica, empaque), union en T exacta (5)
python Test/test_flat_die.py             # cabezal plano con percha: curvas reducidas, Winter-Fritz uniforme, cabezal en T frente a lubricacion, temperatura, material PP (8)
python Test/test_hele_shaw_batch.py      # Inyeccion fase 0: ensamblaje rapido, llenado por lotes (masa, energia, frente a nodo a nodo) (5)
python Test/test_dual_domain.py          # Inyeccion fase 1: STEP, pieles y espesor (placa, cuna, nervio), tira solida exacta, no isoterma = plano medio (6)
python Test/test_runners.py              # Inyeccion fase 2: fluidez del tubo, frente del canal, cavidades simetricas, molde de familia = balance de caudales (6)
python Test/test_cold_runner.py          # Inyeccion fase 2b: canal frio (T(r) en cada tubo): luz libre exacta, conduccion de Bessel, Graetz, adiabatico, = canal caliente, entrada congelada (7)
python Test/test_fiber_orientation.py   # Inyeccion fase 3 (nucleo): Folgar-Tucker, cierres, contraccion cerrada, orbita de Jeffery, esfera exacta, elongacion (6)
python Test/test_hele_shaw_fibers.py     # Inyeccion fase 3: fibras en el llenado por capas (estado estacionario de cortadura, perfil, capa congelada) (3)
python Test/test_mold.py               # Inyeccion fase 4a: molde (conduccion 3D con interfaz y conveccion), cavidad sobre el molde frente a 1D, balance de energia (5)
python Test/test_cycle.py              # Inyeccion fase 4b: ciclo del molde (enfriamiento hasta expulsion, molde abierto, regimen periodico) frente a 1D, limites del molde (4)
python Test/test_cooling.py            # Inyeccion fase 4c: canales de refrigeracion (Gnielinski, refrigerante que se calienta, bloque con orificios de gmsh, ciclos) (5)
python Test/test_elasticity.py        # Inyeccion fase 5a: solido elastico 3D con deformacion inicial (parche, placa libre sin tension, placa sujeta, bimetal de Timoshenko) (4)
python Test/test_warpage.py           # Inyeccion fase 5b: alabeo de una placa desde T(z) (enfriamiento de dos caras, contraccion PVT, curvatura frente a la formula, cadena completa) (4)
python Test/test_micromechanics.py   # Inyeccion fase 5c: fibras anisotropas (Eshelby, Mori-Tanaka, promedio de orientacion, contraccion Rosen-Hashin, laminado en el solido, matriz desde el PVT del compuesto) (7)
python Test/test_part_warpage.py     # Inyeccion fase 5d: alabeo de piezas CAD (punto mas cercano en las pieles, contraccion uniforme sin tension en la caja con nervio, placa STEP, enfriamiento de paredes finas, dos mitades del molde distintas, PVT del compuesto como el de la matriz) (8)
python examples/Example_Warpage_Box_STEP.py   # llenado con canal frio y fibras, enfriamiento y alabeo de la caja con nervio desde su STEP (3 min)
python Test/test_wall_warpage.py     # Soplado S6: contraccion y alabeo (contraccion uniforme, cilindro con gradiente, tubo soplado; cristalizacion de la pared, orientacion congelada, tensiones en el molde frente a la pared por capas en 1D, PEAD tipico; pared 3D de tet10 en esfera, lamina y cilindro) (11)
python Test/test_membrane3d.py       # Soplado S5: membrana 3D (distancia a un molde de triangulos, esfera elastica en octante ordenes 2 y 4, esfera viscoelastica frente a EDO, tubo en prisma cuadrado frente a la solucion exacta, esfera en esfera, esfera en cilindro y tubo sujeto 3D frente a axisimetricos, pellizco y soplado, paso del parison a 3D, VTK) (10) (2 min)
python Test/test_parison.py          # Soplado S4: parison (hinchamiento en dado anular: tapon sin hinchamiento, limite de ranura plana, independiente del largo; descuelgue newtoniano exacto y rotura, limites elastico y de Maxwell rapido; programacion del espesor, paso a la membrana y soplado) (8) (1 min)
python Test/test_membrane.py         # Soplado S1 a S3: membrana axisimetrica hiperelastica por volumen (tubo exacto, esfera neo-Hookeana con su maximo y ordenes 2 y 4, Mooney-Rivlin, Laplace), soplado en el molde con adherencia (distancia al perfil, arrugas, lamina en una caja frente a la solucion exacta, esfera en esfera, esfera en cilindro) y fundido viscoelastico en el tiempo (esfera Maxwell/Giesekus y gas de la linea frente a EDO, limite elastico, columna de calor, tubo sujeto soplado entero con calor) (15) (1.5 min)
python Test/test_3d_turbulence.py        # 3D fase 5: distancia a la pared, canal SA/SST 3D = 2D y DNS, tangente, conducto cuadrado (4)
python Test/test_3d_viscoelastic.py      # 3D fase 4: ecuacion de b en 3D, homogeneos frente a solve_ivp, tangente, 3D = 2D (tambien no isotermo, difusion, modos PTT), conducto, bloques (7)
python Test/test_3d_polymer.py           # 3D fase 3: leyes, Cross-WLF + calor, compresible, deslizamiento (3D = 2D), tangente, dado ancho (7)
python Test/test_3d_flow.py              # 3D fase 2: Poiseuille, conducto frente a la serie, tuberia frente al axisimetrico, Ethier-Steinman estacionario y transitorio, SUPG/PSPG, bloques (9)
python Test/test_turbulence.py            # Etapa 16: distancia a la pared, canal turbulento Re_τ 180/395, límite laminar, tangente, viscosidad turbulenta (5)
python Test/test_post_plot.py             # posprocesado 1: Result y plot() en 1D, 2D (Q4, T3, axisimétrico), vectores, transitorio, 3D (7)
python Test/test_post_analysis.py         # posprocesado 2: puntos, perfiles, historias, integrales y flujos frente a valores exactos (7)
python Test/test_post_animation.py        # posprocesado 3: GIF/MP4 en 1D, 2D y 3D, escala fija, errores (7)
python Test/test_post_presets.py          # posprocesado 4: campos derivados, flujo con líneas de corriente, inyección y frente (6)
python Test/test_post_report.py           # posprocesado 5: informe por dimensión y física, caso de inyección (5)
```

Todas deben pasar antes de hacer un commit que toque el núcleo (`Source/`).

## Estructura del proyecto

```
Source/
  core.py                      Model: ensamblado, solve(), postprocesado
  Material.py                  propiedades del material (k, rho, Cp, ...)
  enums.py                     tipos de elemento, solvers, estudios
  logger_config.py             registro en Logs/ (un archivo por ejecución)
  Pre_processing/
    Mesh.py                    Mesh, Node, Element; generación 1D y 2D (Q4), boundary_facets
    Elements.py                registro de elementos de referencia (line2, line3, tri3, quad4)
    BasisFunctions.py          funciones de forma Q4 (numpy)
  Physics/
    Physics.py                 clase base de física (campos, BC, add_terms y build_system)
    Coupled.py                 CoupledPhysics: varias físicas en un modelo (Model(psc=[ht, mt]))
    HeatTransfer.py            ht: conducción, convección, radiación, BC en nodos y aristas
    MassTransfer.py            mt: especies, reacciones acopladas, BC en nodos y aristas
    Darcy.py                   darcy: flujo en medios porosos (presión) y velocidad de Darcy
    FluidFlow.py               ff: flujo incompresible (Stokes y Navier–Stokes, no newtoniano, calentamiento viscoso) con PSPG/SUPG/LSIC
    Rheology.py                leyes de viscosidad μ(γ̇, T): potencia, Carreau–Yasuda, Cross, Cross–WLF, Bingham, Herschel–Bulkley, Arrhenius, WLF (Carreau-WLF de Cadmould)
    Turbulence.py              sa: Spalart–Allmaras (SA-neg), distancia a la pared, viscosidad turbulenta
  Post_processing/
    Result.py                  vista uniforme de la solución (campos, pasos, magnitud, rangos) y campos derivados de la velocidad
    Plot.py                    plot() 1D/2D/3D y Post (la API de model.post)
    Analysis.py                puntos, perfiles, historias, integrales, medias y flujos
    Animation.py               GIF/MP4 de soluciones transitorias y del frente de llenado
    Presets.py                 flow(), streamlines(), injection()
    Fields.py                  nombres, unidades y mapas de color de los campos
    Report.py, Viewer.py, VTK.py   informe HTML, visor pyvista y salida VTK
  Primals/                     campos escalares y vectoriales (valores nodales)
  Simulation/
    Discretization.py          geometría en los puntos de Gauss y facetas (cualquier dimensión)
    DofLayout.py               campos, componentes y numeración de DOF
    Operators.py               operadores de forma débil vectorizados (einsum), escalares y vectoriales
    PointwiseLaw.py            leyes no lineales con jacobianos automáticos (JAX)
    System.py                  matrices, términos no lineales (leyes de valores y de gradientes) y BC
    Solvers.py                 modelSolver: lineal, Newton, transitorio θ (lineal) y no lineal θ/BDF2 con Newton por paso
    DirectSolver.py            PARDISO / SuperLU
    IterativeSolver.py         BiCGSTAB, GMRES, CG con iLU
Test/                          pruebas automáticas (ver arriba) y cuadernos antiguos
Logs/                          registros de cada ejecución
```

## Convenciones

- **Unidades:** las temperaturas se introducen en °C. La radiación convierte a Kelvin internamente.
- **Flujos de contorno:** `addBC_HeatFlux` y `addBC_HeatFluxEdges` reciben el flujo que **sale** del dominio,
  `q = -k dT/dn` con `n` hacia afuera (valor positivo = pierde calor).
- **Convección:** `Newton` usa `q_saliente = h (T - T_ext)`.
- **Numeración:** los nodos se numeran desde 0 en el orden de creación de la malla. En 2D, a lo largo de x primero.

## Licencia

GNU General Public License v3.0. Ver `LICENSE.md`.
