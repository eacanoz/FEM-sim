# Dominios móviles: piezas rígidas superpuestas a la malla (`MovingBody`)

Tornillos de extrusora, rotores de mezclador interno y rodetes de tanque giran vueltas completas. Una malla que los siga se enreda, así que
la malla se queda fija (la del barril o del tanque) y la pieza se mueve sobre ella como una región donde el fluido está obligado a moverse
con el sólido. Plan y fases siguientes: `docs/PLAN_DOMINIOS_MOVILES.md`.

Con inercia y un tanque o una carcasa redondos, el marco que gira con la pieza da el régimen permanente en un solo estacionario: `docs/fisicas/marco_rotatorio.md` (`ff.addRotatingFrame`, D5). Allí una pieza de este documento puede quedar en reposo en el marco (`frame.body`).

## 1. Formulación

La pieza ocupa `χ(x,t) = 1` (0 fuera) y su velocidad es la de un sólido rígido, `u_s = V + ω × (x − c(t))`. La ecuación de cantidad de
movimiento recibe una penalización (Brinkman):

    R_u += ∫ κ χ (u − u_s) · v,        κ = C μ_ref / h²   (por elemento)

* `χ` se evalúa en los puntos de Gauss: la pieza corta los elementos a la resolución de la cuadratura.
* **Elección de C (100 por defecto).** Si los puntos de Gauss interiores de un elemento cortado se fijan a la velocidad rígida, el elemento
  queda casi fijo entero, porque su velocidad es un polinomio. Con una penalización rígida la pared se desplaza hacia fuera una fracción de
  elemento. Con una blanda el flujo entra en una capa de Brinkman de espesor `h/√C`. C = 100 equilibra las dos. Couette con 20 elementos en
  la holgura: par al 2.4 % (P1) y al 1.8 % (Taylor-Hood); con C = 1e4, 16 % y 8 %. Dentro de la pieza el deslizamiento es del orden de
  `∇p h² / (C μ)`.
* **La penalización en el PSPG, con su reacción en τ.** El residuo de momento del PSPG lleva `σ (u − u_s)`, con `σ = Σ κ χ`, y τ pasa a
  ser `τ_b = 1/√(τ⁻² + σ²)`, la estabilización de un término de Brinkman (`FlowTerm`, y `ImmersedPSPGTerm` en el flujo lineal).
  * Sin la penalización, ese residuo es `∇p` dentro de la pieza (la penalización lo equilibra), y `τ ∇q·∇p` hace que el flujo se comprima
    allí. En una sección de doble husillo, el trabajo `−∫ p div u` era el 40 % de la potencia del par y crecía al afinar la malla, y la
    potencia salía menos de la mitad de la de Taylor-Hood.
  * Con la penalización y el τ de antes, `τ κ = C/12` domina las filas de continuidad de los elementos cortados y la presión pierde la
    escala (en Couette, un rango de presión 1000 veces el exacto). La reacción mantiene `τ κ < 1`.
  * `flow.pspg_bodies = False` vuelve a la forma anterior. Con piezas, `FlowTerm` usa su camino de numpy, no el núcleo compilado.
* **Penalización rígida en el interior (`interior_penalty`, 1e4 por defecto).** C = 100 es la elección de la banda de la pared. En los
  elementos que quedan enteros a más de un elemento dentro de la pieza (todos sus nodos a `φ < −h`) la penalización sube a
  `interior_penalty · μ_ref / h²`. Con C = 100 en todo el interior, la pieza es un medio poroso de permeabilidad `h²/C`, y en una pieza
  gruesa con malla gruesa por dentro la masa la atraviesa: en la sección de doble husillo, con unos 100 bar a través de las crestas, esa
  filtración se llevaba un tercio de la potencia y no bajaba al afinar las holguras. La banda de la pared no cambia (sigue siendo C = 100),
  así que el par de Couette es el mismo. `interior_penalty = C` vuelve a la forma anterior. `MovingBody.coefficient` da `κ χ` con las dos.
* **Sin indicador suavizado.** Cualquier cola de `χ` multiplicada por la penalización se vuelve rígida, así que solo engorda la pieza.
* `μ_ref` es la viscosidad del flujo, o `mu0` de su ley de viscosidad. Si la ley no tiene `mu0`, hay que darla (`MovingBody(mu_ref=...)`).
  Conviene una del orden de la viscosidad en las holguras.

La fuerza del fluido sobre la pieza es `∫ κ χ (u − u_s) dV` y el par, `∫ (x − c) × κ χ (u − u_s) dV` (`body_loads`). En 2D son por unidad
de profundidad.

## 2. Tiempo

* **Estacionario:** la pieza está en su posición de `flow.moving_time`.
* **Transitorio:** el término se reconstruye con el tiempo del paso. `System.set_time` llama a `set_time` de los términos que lo tienen,
  también en el nivel antiguo de Crank–Nicolson. El movimiento empieza en `flow.moving_time`.
* **Cuasi-estacionario (`quasi_steady_sweep`):** en flujo reptante (masas fundidas, Re ≈ 0) la velocidad en cada instante depende solo de
  dónde están las piezas. Un problema estacionario por posición describe una vuelta entera sin integrar en el tiempo. Devuelve los campos
  y las cargas por posición.

## 3. Uso

```python
from Source.Pre_processing import Shapes
from Source.Physics.MovingBody import MovingBody, RigidMotion, body_loads, quasi_steady_sweep

flow.addBC_NoSlipEdges(mesh.boundary_edges())                                   # barril
for center, angle0 in (((0, 0), 0.0), ((C, 0), Shapes.twin_screw_offset(2))):
    flow.addMovingBody(MovingBody(Shapes.booy_profile(2, C, R, center),
                                  RigidMotion(center, omega=omega, angle0=angle0)))
sweep = quasi_steady_sweep(model, np.linspace(0, np.pi / omega, 9))            # medio giro
torques = [[load['torque'] for load in loads] for loads in sweep['loads']]
```

La forma se da en su posición de `t = 0`, con el punto de referencia en `center`. `RigidMotion(center, omega, velocity, angle0, axis)`
acepta giro y traslación en 2D y 3D. `omega(t)` y `velocity(t)` funcionan si se dan también sus integrales (`angle`, `displacement`), por
ejemplo para una rampa de arranque o un pistón que oscila. `body.nodal_fraction(mesh, t)` da `χ` en los nodos para dibujar la pieza.

### Formas (`Source/Pre_processing/Shapes.py`)

Son funciones de nivel con `φ < 0` dentro y se combinan con `|` (unión), `&` (intersección) y `-` (diferencia).

| Forma | Uso |
|---|---|
| `circle`, `box`, `polygon`, `polar` | piezas generales (`circle` con centro 3D es una esfera) |
| `cylinder` | rotor 3D |
| `booy_profile(n, C, R, clearance=0)`, `booy_radius`, `booy_angles`, `twin_screw_offset(n)` | husillo autolimpiante corrotante de n filetes (Booy, 1978); el segundo husillo va girado `twin_screw_offset(n)`. `clearance` deja esa holgura entre husillos (perfil de la distancia C − holgura): sin ella se tocan y la cizalla del engrane crece sin límite al afinar la malla |
| `impeller(n, R, ancho, cubo)` | rodete de palas rectas visto desde el eje |
| `helical(perfil, paso)` | tornillo 3D: la sección en z es el perfil girado `2π z / paso` |
| `extruded(perfil, longitud, ángulo)` | disco de amasado 3D |

## 4. Validación (`Test/test_moving_body.py`)

| Caso | Resultado |
|---|---|
| Couette entre un disco inmerso que gira (R1 = 0.5) y una pared fija (R2 = 1), malla que no ve el disco | velocidad en la holgura al 2.0 % → 1.3 % y par al 2.5 % → 1.2 % (P1, h = 0.05 → 0.025, primer orden); Taylor-Hood: 1.5 % y 1.8 %; rotación rígida dentro a 1e-5 |
| Perfiles de Booy de 1, 2 y 3 filetes girando juntos | el contorno de uno toca el otro en cada ángulo sin entrar (φ ≥ 0 con mínimo ≤ 2e-3 R) |
| Placa girada 0.7 rad por el movimiento frente a un polígono ya girado | el mismo flujo (1e-8) |
| Marcha transitoria casi reptante hasta t = 0.5 | igual al estacionario con la placa a 0.5 rad (2 %), distinto del de 0 rad |
| Barrido cuasi-estacionario de un rodete de 2 palas | el par se opone al giro y se repite tras media vuelta (5 %) |
| Rotor 3D (cilindro en una caja) y tornillo helicoidal | velocidad rígida dentro, par sobre z; la hélice es el perfil girado |
| Sección de doble husillo (perfiles de Booy con 1 mm de holgura), P1 frente a Taylor-Hood | trabajo de la presión: 41 % → 46 % de la potencia sin la penalización en el PSPG, 33 % → 18 % con ella (h = 1 → 0.7 mm); potencia 12909 W/m frente a 11806 de Taylor-Hood (3830 sin ella) |
| Rotor de Booy de 2 filetes en un barril redondo frente a una malla ajustada (`Test/test_extruder.py`) | par a −2.2 % con el interior rígido (−3.2 % con C = 100 dentro); caudal por la holgura igual por cada línea radial (3.4 %) y al de la lubricación (3 %) |
| Par de husillos con 1 mm de holgura, un ángulo, frente a una malla ajustada (17141 W/m) | potencia a −9.2, −5.5 y −3.8 % con 0.30, 0.20 y 0.14 mm en las holguras (interior rígido); con C = 100 dentro, −34 % |

Ejemplo: `examples/Example_Twin_Screw_2D.py`, sección de un doble husillo bilobular (D = 38 mm, C = 32 mm, holgura de 1 mm, 100 rpm,
1000 Pa·s) en un barril en ocho. Hace 9 posiciones en medio giro en unos 10 s con 8000 nodos y da el par de cada husillo y la potencia frente
al ángulo (`resultados_vtk/doble_husillo_2d.png`).

## 5. Limitaciones

* Primer orden en h junto a la pared de la pieza. Las holguras de cresta necesitan varios elementos: con 0.6 mm en una holgura de 1 mm, el
  par del ejemplo es solo indicativo. Se probó `χ` como fracción de volumen por subceldas en los elementos cortados: mejora el Couette con
  Taylor-Hood (par de −1.0 % a −0.2 %) pero empeora P1 con C = 100 y cambia poco la sección de doble husillo (unos 3 %), así que no se
  adoptó. Lo que sí cambiaba el resultado era la filtración por el interior (arriba).
* Con elementos lineales queda la compresión habitual del PSPG, que baja con h (en la sección de doble husillo, el trabajo de la presión
  es el 33 % y el 18 % de la potencia con 1 y 0.7 mm). Con Taylor-Hood es cero; úsese para balances de energía.
* En la banda de elementos cortados, la reacción debilita la estabilización y la presión oscila más (en Couette, un rango de 3.5 en la
  banda frente a 1.0 sin ella, y 0.3 en el fluido en ambos casos). La fuerza sobre la pieza sale de la penalización, no de esa presión.
* No hay marco rotatorio ni malla deslizante (fases D5 y D6 del plan). El canal desarrollado de un husillo simple, las condiciones
  periódicas y el análisis de las holguras de cresta (D4) están en `docs/fisicas/extrusora.md`. El calor en las piezas (D2) está en
  `docs/fisicas/calor_piezas_moviles.md`, y el trazado de partículas y los índices de mezcla (D3) en `docs/fisicas/analisis_mezcla.md`.
* En axisimetría la pieza solo puede trasladarse a lo largo del eje (por ejemplo, un pistón).
