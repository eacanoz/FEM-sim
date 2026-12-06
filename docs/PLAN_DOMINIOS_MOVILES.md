# Plan: dominios móviles (tornillos, rotores y tanques de mezcla)

Objetivo: simular piezas rígidas que se mueven dentro del fluido sin límite de recorrido. Los casos son el tornillo de una extrusora (simple y
doble husillo), los rotores de un mezclador interno y el rodete de un tanque agitado. El contorno de estas piezas da vueltas completas. La
malla deformable de `PLAN_MALLA_MOVIL.md` (`MeshMotion`, ALE) se enreda en una fracción de vuelta, así que hace falta otro método.

## Métodos y cuándo sirve cada uno

| Método | Idea | Bueno para | Limitación |
|---|---|---|---|
| **Superposición de mallas** (MST, penalización de Brinkman) | Malla fija del canal o del barril. La pieza es una región que se mueve sobre ella y fuerza `u = u_sólido` con una penalización `κ χ(x,t) (u − u_s)` | Doble husillo, mezcladores internos, rodetes con cualquier forma, holguras que cambian con el ángulo | La interfaz queda borrosa en un elemento: el error es de primer orden en h junto a la pared. Hace falta afinar la malla en la holgura |
| **Marco rotatorio** (MRF/SRF) | Se resuelve en el marco del tornillo o del rodete, con fuerzas de Coriolis y centrífuga | Un solo husillo (en el marco del tornillo, el barril gira), tanque sin deflectores | La geometría debe verse igual en ese marco. En flujo reptante (polímero) las fuerzas de inercia sobran y basta mover el barril con una condición de velocidad, cosa que ya se puede hacer |
| **Malla deslizante** | Una submalla gira rígida y se une a la fija por una interfaz no conforme (mortar/Nitsche) | Tanques con inercia y deflectores, transitorios con pared exacta | Interfaz no conforme: es el más costoso de programar |
| **ALE con remallado** (ya existe) | La malla sigue el contorno y se remalla al degradarse | Desplazamientos limitados (soplado, superficie libre) | No sirve para vueltas completas |

**Decisión.** El primer método es la superposición de mallas. Es el que usa la industria para doble husillo y mezcladores internos. Usa la
malla fija y los solvers que ya hay, funciona igual en 2D y 3D y admite cualquier forma de pieza. En flujo reptante (polímeros, Re ≈ 0)
la velocidad en cada instante depende solo de la posición de las piezas. Por eso una ronda de problemas estacionarios en ángulos
sucesivos (cuasi-estacionario) describe una vuelta completa, sin integrar en el tiempo. El marco rotatorio con inercia y la malla
deslizante quedan para los tanques agitados con fluidos de baja viscosidad.

## Fases

| Fase | Contenido | Estado |
|---|---|---|
| D1. Cuerpos rígidos superpuestos | Formas con función de signo (`Source/Pre_processing/Shapes.py`): círculo, caja, polígono, unión y diferencia, perfil autolimpiante de Booy para doble husillo, rodete de palas, hélice 3D a partir de un perfil 2D. Cinemática rígida (`RigidMotion`: giro y traslación, 2D y 3D). Término de penalización en el flujo (`ff.addMovingBody`); depende del tiempo en estudios transitorios y de `flow.moving_time` en estacionarios. Marcha cuasi-estacionaria (`quasi_steady_sweep`). Fuerza y par sobre cada cuerpo. Validación: Couette entre cilindros (par al 1.2 % con P1, primer orden), autolimpieza del perfil de Booy, giro de un cuerpo equivalente a girar la geometría, marcha transitoria, rotor 3D. Ejemplo `examples/Example_Twin_Screw_2D.py` | **hecha 2026-12-06** (`docs/fisicas/dominios_moviles.md`, `Test/test_moving_body.py`) |
| D2. Calor con piezas móviles | La pieza como sólido en la ecuación de calor (`ht.addSolidBody`: conductividad y capacidad del acero dentro de χ, convección con su velocidad rígida, temperatura fija en la pieza o en un núcleo). Disipación de la penalización como fuente (el calor generado es la potencia del par). Medias del período para piezas que giran (`PeriodAverage`, `ht.setPeriodAverage`), con el flujo medio corregido para conservar el calor. Holgura entre husillos en el perfil de Booy. Validación: cilindro inmerso, Couette con calentamiento viscoso (pieza sin atemperar y atemperada), mancha caliente que gira, tangente, balance exacto con las medias. Ejemplo `examples/Example_Twin_Screw_Heat_2D.py` | **hecha 2026-12-06** (`docs/fisicas/calor_piezas_moviles.md`, `Test/test_moving_heat.py`) |
| D3. Análisis de mezcla | Trazado de partículas en el campo dependiente del ángulo (RK4, localizador con árbol k-d, interpolación periódica en el tiempo, partículas devueltas fuera de las piezas), distribución de tiempos de residencia con pesos de caudal, deformación acumulada, tipo de flujo λ (Manas-Zloczower), estiramiento de líneas materiales y su eficiencia, índice de entropía, intensidad y escala de segregación. Exportación para ParaView. Validación: flujos lineales exactos, campo periódico, RTD de Poiseuille frente a la exacta, tanque con rodete. Ejemplo `examples/Example_Twin_Screw_Mixing_2D.py` | **hecha 2026-12-06** (`Source/Post_processing/Mixing.py`, `docs/fisicas/analisis_mezcla.md`, `Test/test_mixing.py`) |
| D4. Extrusora: casos de uso | Canal desarrollado de un solo husillo (barril en movimiento, curva caudal–presión frente a la teoría de Tadmor), sección 2D de doble husillo (caudal de arrastre y presión en la holgura según el ángulo), elemento 3D de transporte y de amasado, con potencia y par frente a referencias publicadas | pendiente |
| D5. Marco rotatorio con inercia (MRF/SRF) | Coriolis y centrífuga en una zona o en todo el dominio, para tanques sin deflectores y como estado inicial de D6. Validación con rotación de sólido rígido y con correlaciones de número de potencia | pendiente |
| D6. Malla deslizante | Submalla que gira rígida e interfaz no conforme (Nitsche) con la parte fija. Tanques con deflectores en régimen transitorio. Comparación con D1 en el mismo tanque | pendiente |
| D7. Llenado parcial | Doble husillo parcialmente lleno: el conjunto de nivel de `PLAN_MULTIFASE.md` junto con los cuerpos superpuestos | pendiente |

## Notas de diseño de D1

* Penalización `κ = C μ_ref / h²` por elemento, con `C = 100` por defecto. Una penalización rígida desplaza la pared hacia fuera una fracción
  de elemento, y una blanda deja pasar el flujo en una capa de `h/√C`. C = 100 equilibra las dos (Couette: par al 2.4 % frente al 16 % con
  C = 1e4).
* La penalización entra en el residuo del PSPG con su reacción en τ (`τ_b = 1/√(τ⁻² + σ²)`). Con el τ de antes, `τ κ = C/12` dominaba la
  continuidad de los elementos cortados y destruía la presión; sin la penalización, el flujo se comprimía dentro de las piezas (abajo).
* `χ` se evalúa en los puntos de Gauss, sin suavizar: con la penalización, cualquier cola de un indicador suave se vuelve rígida.
* El sistema publica el tiempo a los términos que lo piden (`System.set_time` llama a `term.set_time`). Así el cuerpo se mueve dentro de
  la marcha transitoria del solver, y también en el nivel antiguo de Crank–Nicolson.
* La fuerza que el fluido hace sobre el cuerpo es `∫ κ χ (u − u_s) dV`, y el par es `∫ (x − c) × κ χ (u − u_s) dV`.
* Mejora posible de precisión (con D4): cuadratura refinada en los elementos cortados o fracción de volumen por subceldas, para pasar del
  primer orden actual. En la sección de doble husillo con 1 mm de holgura, la potencia da 7125, 7824 y 8471 W/m con 0.30, 0.20 y 0.14 mm
  en las holguras (Taylor-Hood): primer orden, unos 9500 extrapolados.
* Corregido después de D2 (2026-12-06): sin la penalización en el residuo del PSPG, el flujo P1 se comprimía dentro de las piezas. El
  trabajo `−∫ p div u` era el 40 % de la potencia en la sección de doble husillo y no bajaba con h, y la potencia salía la mitad de la de
  Taylor-Hood. Con la penalización y la reacción en τ baja con h (19 % → 11 %) y la potencia coincide con Taylor-Hood al 7 %. Las partículas
  de D3 devueltas fuera de un rodete bajaron de 1.5 a 0.4 por partícula.

## Notas de diseño de D2

* La pieza entra en el calor con `χ` como en el flujo. Dentro, su capacidad se mueve con `u_s`, y su temperatura se puede fijar en un núcleo.
* Un estacionario en cada ángulo no sirve para perfiles que giran: el acero que ocupa el lugar de la masa es una fuente falsa (±20 % del
  calor). Se usan las medias del período (los tiempos térmicos son de segundos a decenas de segundos y el período de una fracción de
  segundo) o una marcha transitoria.
* El flujo medio de capacidad calorífica se proyecta a uno libre de divergencia en el espacio de T. Así el balance de calor es exacto con
  cualquier elemento.
