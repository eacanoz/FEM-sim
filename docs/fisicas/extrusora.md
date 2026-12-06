# Extrusora: canal de un husillo, condiciones periódicas, holguras de cresta (fase D4) y modelo 1D de plastificación

Casos de uso de extrusión sobre las piezas superpuestas de `docs/fisicas/dominios_moviles.md`: el canal desarrollado de un husillo simple
frente a la teoría de Tadmor, las holguras de cresta de un doble husillo frente a la lubricación, y el husillo entero en 1D (tolva, tapón de
sólidos, fusión y fundido; sección 7). Para eso hacen falta condiciones
periódicas, que sirven también fuera de la extrusora. Código: `Source/Physics/Extruder.py`, `Model.addPeriodic` (`Source/core.py`) y
`System.tie_periodic` (`Source/Simulation/System.py`). Plan: `docs/PLAN_DOMINIOS_MOVILES.md`.

## 1. Condiciones periódicas (`model.addPeriodic`)

```python
model.addPeriodic(mesh.boundary_faces(lambda x, y, z: z > Lz - tol), shift=(0, 0, -Lz), jumps={'p': -G * Lz})
model.addPeriodic(mesh.boundary_edges(lado), angle=-A)              # sector: giro alrededor de center sobre axis
```

* Las caras dadas son las **esclavas**. Su imagen `R (x − c) + c + shift` debe caer sobre nodos de la malla (malla periódica, tolerancia
  1e-6 del tamaño del modelo); si no, se rechaza.
* Cada grado de libertad esclavo se ata al maestro: `x_e = Σ w x_m + salto`. Las cadenas (una esquina esclava de dos condiciones) se
  resuelven hasta grados libres, y un ciclo se rechaza. Los campos vectoriales giran con la condición: `u_e = Rᵀ u_m` (sector de Couette).
* **Salto de presión** (`jumps={'p': Δ}`): la presión del esclavo es la del maestro más Δ. Como la presión entra sin derivar en la forma
  débil, el salto deja una tracción `Δ n` en las caras esclavas, que se añade sola. Sin ella el momento no está equilibrado (error del
  100 % en la velocidad de un canal con gradiente).
* Una condición de Dirichlet sobre un esclavo pasa a su maestro.
* El sistema lleva las ataduras en `System._ties` (`tie_dofs`, `tie_periodic`); `restrict_to_linear_subspace` usa el mismo mecanismo.

## 2. Canal desarrollado de un husillo simple (`ScrewChannel`)

Modelo de placas de Tadmor resuelto en 3D en el marco del husillo: el canal se desenrolla sobre un plano, los filetes están quietos y el
barril desliza sobre ellos con `V_b = π D N`. Con `φ` el ángulo de la hélice (`tan φ = paso / (π D)`):

    V_bx = −V_b sin φ (a través del canal),   V_bz = V_b cos φ (a lo largo),   G_x = G_a cos φ,   G_z = G_a sin φ

* **Celda:** un período a través del canal (canal W más filete e, normal a los filetes), toda la profundidad H y una rebanada a lo largo
  del canal, periódica en z con el salto `G_z L_z`. Con holgura δ entre cresta y barril es periódica también a través del canal, con el
  salto `G_x (W + e)` de una vuelta: la fuga sobre el filete lleva el arrastre del barril y el retroceso por presión. Sin holgura la celda
  es el canal solo, con paredes a los lados. Malla estructurada de hexaedros de 27 nodos (Taylor-Hood).
* **Esquinas:** donde el filete toca el barril las esquinas son de la pared (velocidad nula). Si se las queda el barril, el flujo atraviesa
  el filete y el caudal tiene un error de primer orden (−9 % con la malla gruesa); así es de segundo orden.
* **Caudal** a través de un plano normal al eje, p filetes: `Q = p [Q_z + cot φ (W + e) q_L]`, con `Q_z` el caudal a lo largo del canal y
  `q_L` la fuga por unidad de longitud de filete.
* **Potencia** por metro de husillo: las reacciones de los nodos del barril por su velocidad, `p P_z / sin φ`. Se cumple
  `potencia = disipación + G_a Q` a la precisión del Newton (`nonlinearTol` controla ahora también el Newton estacionario; el canal usa
  1e-14).
* **Referencia (newtoniano, sin holgura):** `Q_z = F_d V_bz W H / 2 − F_p W H³ G_z / (12 μ)` con los factores de forma de Tadmor y Klein
  (`tadmor_shape_factors`, `tadmor_channel_flow`).

```python
from Source.Physics.Extruder import ScrewChannel
from Source.Physics.Rheology import PowerLaw

canal = ScrewChannel(D=60e-3, H=6e-3, pitch=60e-3, e=6e-3, clearance=0.3e-3, law=PowerLaw(1e4, 0.4), nx=16, ny=6)
r = canal.solve(rpm=60, gradient=40e6)          # gradiente axial dp/da [Pa/m], positivo contra el bombeo
r['Q'], r['leakage'], r['power'], r['torque'], r['dissipation']
```

## 3. Holguras de cresta de un doble husillo (`crest_gaps`, `radial_flux`)

En el marco de un husillo que gira dentro de un barril redondo, el barril desliza a `−ω R_B` y la holgura no cambia: el flujo es
estacionario allí y el caudal es el mismo por cada línea radial de la cresta. `crest_gaps(model, cuerpo, filetes, C, R, R_B, μ)` da, por
cresta, su ángulo, el caudal por la holgura `q`, la diferencia de presión `Δp` a través de la parte de la holgura más fina que
`span · (R_B − R)` y el caudal que la lubricación (Reynolds) da para ese `Δp`:

    q_lub = (−ω R_B / 2 ∫ h⁻² ds − Δp / (12 μ)) / ∫ h⁻³ ds

Si la holgura está resuelta, `q ≈ q_lub`. Las crestas que miran al otro husillo (en el engrane) se marcan `valid = False`.
`radial_flux(model, centro, ángulo, r0, r1, omega)` integra el caudal por una línea radial en el marco que gira, y `field_at` interpola
un campo en puntos sueltos.

## 4. Validación (`Test/test_extruder.py`)

| Caso | Resultado |
|---|---|
| Canal plano periódico con salto de presión (Poiseuille) | exacto con Q4 y T6 (8e-16, 2e-15); T3 3e-3 |
| Sector de 60° de un Couette con periodicidad girada (Taylor-Hood) | `u_θ` a 7e-5 y `u_r` a 5e-5 del exacto |
| Canal sin holgura frente a Tadmor, con y sin gradiente | −6.3e-3 → −1.6e-3 (12×4 → 24×8, segundo orden); potencia = disipación + G Q a 1e-15 |
| Canal con holgura de 0.2 mm | fuga −3.91e-6 frente al arrastre `V_bx δ/2` −3.81e-6; parte de presión −1.15e-8 frente a la lubricación −1.21e-8; potencia = disipación + G Q (newtoniano y ley de potencia) a 1e-9 |
| Rotor de Booy de 2 filetes en barril redondo frente a malla ajustada (169.56 N·m/m) | par 165.8 (−2.2 %) con el interior rígido, 164.1 con C = 100 dentro; caudal igual por 12 líneas radiales (3.4 %) y al de la lubricación (−2.8 %, −3.6 %) |
| Par de husillos con 1 mm de holgura, un ángulo, frente a malla ajustada (17141 W/m, igual con 0.2, 0.1 y 0.06 mm) | −9.2, −5.5, −3.8 % con 0.30, 0.20, 0.14 mm en las holguras (interior rígido); −34 % con C = 100 dentro |

## 5. Ejemplos

**`examples/Ejemplo_Extrusora_Husillo.ipynb`** (cuaderno de aplicación): una extrusora de 60 mm con PP de la biblioteca (Cross–Arrhenius
a 230 °C). Muestra los campos dentro del canal (arrastre, circulación, cizalla y viscosidad, con la fuga sobre el filete), las
características del husillo a 60, 90 y 120 rpm cruzadas con la de un cabezal de lámina con el filtro limpio y sucio (puntos de
operación), la potencia, el par, la energía específica y el calentamiento adiabático, la pérdida de producción por desgaste de la holgura
(0.1 a 0.8 mm) y la presión en las crestas de un doble husillo. Unos 3 minutos en total.

**`examples/Example_Single_Screw_Channel.py`**: característica de un husillo de 60 mm, canal de 6 mm, paso cuadrado (φ = 17.7°), filete de
6 mm, 60 rpm, celda de 16×6 (unos 20 s en total).

| Caso | Caudal a G = 0 | Gradiente de cierre | Potencia a G = 0 |
|---|---|---|---|
| Newtoniano 1000 Pa·s, sin holgura | 25.73 cm³/s (Tadmor 25.82, −0.4 %) | 99.8 MPa/m (Tadmor) | 1488 W/m |
| Newtoniano, holgura 0.3 mm | 24.39 cm³/s (−5 %) | unos 93 MPa/m | 4113 W/m |
| Ley de potencia K = 1e4, n = 0.4, holgura 0.3 mm | 21.46 cm³/s | unos 64 MPa/m | 2089 W/m |

La característica newtoniana es recta. Con la ley de potencia se curva: el retroflujo crece más que en proporción al gradiente, porque la
masa adelgaza donde cizalla más. Casi toda la potencia con holgura se disipa sobre la cresta. Sin holgura la potencia depende algo de la
malla: la velocidad salta en la esquina entre filete y barril (singularidad de la cavidad con tapa). Figura:
`resultados_vtk/husillo_simple_caracteristica.png`.

**`examples/Example_Twin_Screw_Gaps_2D.py`**: la sección autolimpiante de D1 (R = 19, C = 32, R_B = 20 mm, 2 filetes, 100 rpm,
1000 Pa·s), con 0.2 mm en las holguras y Taylor-Hood (72 000 nodos, 7 ángulos en 50 s). La diferencia de presión a través de cada cresta
va de +330 a +410 bar y de −455 a −760 bar según el ángulo: las crestas que se acercan al engrane empujan la masa contra él. El caudal de
la holgura coincide con el de la lubricación al 2–5 %. Potencia media 73 kW/m. Figura: `resultados_vtk/doble_husillo_holguras.png`.

## 6. Limitaciones

* **Canal plano:** sin curvatura (el canal curvo lleva algo menos, del orden de `1 − H/D` en el arrastre), sin temperatura (la ley se toma
  a una T fija), sin cambios de profundidad ni zonas de sólidos y de fusión. Un husillo entero sería una sucesión de secciones
  desarrolladas.
* **Holguras de cresta:** el análisis supone un barril redondo alrededor del husillo (no vale en el engrane) y masa newtoniana para el
  caudal de lubricación.
* **Elementos 3D de transporte y de amasado de doble husillo** (D4d): pendientes. Necesitan la periodicidad axial con giro (ya disponible)
  y referencias publicadas de potencia y par para compararlos.

## 7. Extrusora completa en 1D: tolva, sólidos, fusión y fundido (`Source/Physics/Plasticating.py`)

`ScrewChannel` resuelve en 3D la masa ya fundida. Para el husillo entero, de la tolva a la punta, hay un modelo por zonas a lo largo del
eje, en el mismo marco del husillo y con el canal plano (ángulo de hélice del barril, ancho W normal a los filetes, profundidad H(a) por
tramos). Da la producción, la presión, el lecho sólido y la potencia a lo largo del husillo en unos segundos.

### Zonas

1. **Tolva (Janssen):** `janssen_pressure(ρ_aparente, h, D_tolva, f_pared, K)`, la presión bajo la columna de granza:
   `P0 = ρ g D / (4 f K) [1 − exp(−4 f K h / D)]`.
2. **Tapón de sólidos (Darnell y Mol 1956, forma de placas).** La granza compactada avanza como un tapón. El barril desliza sobre él con
   la velocidad relativa al ángulo de transporte θ, y el caudal fija θ:
   `G = ρ_lecho V_b tanθ tanφ / (tanθ + tanφ) · π H (D − H) · W / (W + e)`.
   Balance de fuerzas en una rebanada: fricción del barril f_b P W a lo largo de la velocidad relativa, reacción del filete de empuje
   `F* = f_b P W sin(θ + φ)`, frenado del núcleo, los flancos y la reacción (f_s):
   `dP/dz = B P`, `B = [f_b cos(θ + φ) − f_s (1 + 2 K H / W) − f_s f_b sin(θ + φ)] / H`. La presión sube de forma exponencial. Un caudal
   por encima de la capacidad del tapón (θ → 90°, el tapón gira con el barril como una tuerca) se rechaza.
3. **Fusión (Tadmor 1967, lecho sólido contiguo).** Empieza donde el barril pasa del punto de fusión `T_m` (no hay zona de retardo). Una
   película de fundido separa el lecho (ancho X, velocidad constante V_sz) del barril, y el barril la arrastra a un charco junto al filete de
   empuje. Con temperatura lineal en la película y la mitad de su disipación hacia la interfaz:
   `ω = Φ √X`, `Φ = √(ρ_m V_bx [k_m (T_b − T_m) + μ V_j² / 2] / (C_s (T_m − T_s) + λ))`, y el lecho se estrecha según
   `d(ρ_s V_sz X H)/dz = −ω`. Canal de profundidad constante: `X/W = (1 − Φ z / (2 ρ_s V_sz H √W))²`; con conicidad lineal
   `H = H1 − A z`: `X/W = [ψ/A − (ψ/A − 1) √(H1/H)]²`, `ψ = Φ / (ρ_s V_sz √W)`. La viscosidad de la película se toma a la cizalla
   `V_j / δ` (espesor medio 2/3 de δ(X)) y a `(T_b + T_m)/2`. La presión en la zona de fusión es la de un canal de fundido de ancho W con
   todo el caudal (el lecho se mueve con la masa).
4. **Fundido:** el canal de Tadmor con los factores de forma, a la viscosidad de la ley en `V_b / H` y a la temperatura del barril.

**Punto de operación** (tolva llena): el caudal con el que la presión en la punta es la que pide el cabezal, `die(Q)`.

**Avisos:**
* `solids_limited`: el tapón no puede llevar el caudal.
* `plugging`: el canal se estrecha más deprisa de lo que funde el lecho (X > W), es decir, el lecho se atasca. Es el origen del
  bombeo irregular (*surging*).
* `starved`: el canal queda parcialmente lleno (presión negativa en el cálculo).
* `unmelted`: llegan gránulos sin fundir a la punta.

```python
from Source.Physics.Plasticating import Polymer, Screw, PlasticatingExtruder, janssen_pressure

pp = Polymer(rho_bulk=520, rho_bed=750, rho_m=740, f_barrel=0.45, f_screw=0.25, K=0.6, T_m=165, heat_of_fusion=100e3, C_s=2100,
             k_m=0.18, Cp_m=2800, law=ley_de_viscosidad)
husillo = Screw(D=60e-3, pitch=60e-3, e=6e-3, sections=[(0.6, 8e-3, 8e-3), (0.6, 8e-3, 3e-3), (0.6, 3e-3, 3e-3)])
ext = PlasticatingExtruder(husillo, pp, barrel=[(0.24, 50), (1.8, 220)], die=lambda Q: dp_cabezal(Q),
                           hopper_pressure=janssen_pressure(520, 0.5, 0.25))
r = ext.run(rpm=90)                # o ext.run(90, G=...) con el caudal impuesto
r['G'], r['P'], r['X_W'], r['melt_start'], r['melt_end'], r['power'], r['torque'], r['specific_energy']
```

### Validación (`Test/test_plasticating.py`)

| Caso | Resultado |
|---|---|
| Janssen: columna baja y columna alta | `ρ g h` (3e-3) y `ρ g D / (4 f K)` (1e-12) |
| Tapón: el caudal desde θ, el ángulo de la velocidad relativa y el balance de fuerzas escrito con vectores | 1e-12 y residuo 1e-9 |
| Tapón con barril frío y profundidad constante | `P0 exp(B z)` a 1e-10; aviso de gránulos sin fundir |
| Lecho en canal de profundidad constante (newtoniano) | perfil cerrado a 4e-15; final de la fusión a 1e-6 |
| Lecho en canal cónico (Tadmor) | perfil cerrado a 2e-9 |
| Película: `Φ √X` frente a la integración numérica del balance de masa y calor a través del lecho | 1e-6 |
| Canal de fundido 1D frente a `ScrewChannel` 3D al mismo gradiente | 2.1e-3 del caudal de arrastre (el error de la malla 3D) |
| Punto de operación con un cabezal y con el doble de resistencia; caudal por encima de la capacidad del tapón; barril frío; compresión brusca | presión en la punta = la del cabezal (1e-6), menos caudal y más presión con el cabezal más cerrado; se rechaza; `unmelted`; `plugging` |

### Ejemplo (`examples/Example_Plasticating_Extruder.py`)

Husillo de 60 mm, L/D 30, con alimentación de 10 D a 8 mm, compresión de 10 D de 8 a 3 mm y dosificación de 10 D a 3 mm. Garganta a 50 °C
durante 4 D y barril a 200/220/230 °C. PP de la biblioteca (datos del sólido representativos), con el cabezal de lámina del cuaderno.

| rpm | kg/h | bar en la punta (máx.) | fusión | kW | kWh/kg |
|---|---|---|---|---|---|
| 60 | 40.1 | 171 (342) | 4.0 → 18.2 D | 4.5 | 0.113 |
| 90 | 60.2 | 202 (414) | 4.0 → 19.9 D | 8.0 | 0.132 |
| 120 | 80.3 | 229 (470) | 4.0 → 21.0 D | 11.8 | 0.147 |

* **Presión:** el máximo está al final de la compresión, y la dosificación (3 mm) pierde presión hasta la del cabezal.
* **Final de la fusión:** se retrasa con las rpm y se adelanta con el barril más caliente. Con el barril a 190 °C, a partir de 70 rpm
  termina después de la compresión (20 D): llegan gránulos a la dosificación.
* **Potencia:** la del tapón de sólidos se concentra al final de la garganta fría, donde la presión del tapón es más alta (calor de
  fricción).

Figura: `resultados_vtk/extrusora_1d.png`. Unos 4 s por punto de operación.

### Límites

* **Constante de la fusión.** `Φ` sale de la deducción de arriba. La forma impresa en Tadmor y Klein (1970) puede diferir en un factor
  numérico, y no se pudo contrastar con el texto. `melting_scale` multiplica `Φ` para calibrarlo con la longitud de fusión medida en una
  máquina (husillo extraído en frío).
* **Isotermo en el fundido.** La masa se toma a la temperatura del barril; la disipación se informa pero no calienta. El calor de fricción
  del tapón no calienta la granza (`T_feed` fija).
* **Sin zona de retardo** (la fusión empieza donde el barril pasa de T_m), sin fuga sobre los filetes, sin curvatura, solo alimentación a
  tolva llena (no dosificada), lecho con velocidad constante (Tadmor).
* **Presión en la zona de fusión** con el canal entero como fundido: una aproximación. El charco de fundido solo con su ancho no sirve al
  principio, cuando es estrecho.
* **Datos del sólido:** la fricción granza–acero depende de la temperatura y de la presión (aquí es constante) y pide medidas.
