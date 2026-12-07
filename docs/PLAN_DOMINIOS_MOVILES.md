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
| D4. Extrusora: casos de uso | Condiciones periódicas (`model.addPeriodic`: traslación o giro, con salto de presión). Canal desarrollado de un solo husillo en 3D (`ScrewChannel`: barril en movimiento, holgura del filete, newtoniano o ley de viscosidad, caudal, fuga, potencia y par) frente a Tadmor. Holguras de cresta de doble husillo según el ángulo (`crest_gaps`: caudal y Δp frente a la lubricación). Penalización rígida en el interior de las piezas (`interior_penalty`). Ejemplos `examples/Example_Single_Screw_Channel.py` y `examples/Example_Twin_Screw_Gaps_2D.py`. Después (D4e): husillo entero en 1D, de la tolva a la punta (`Source/Physics/Plasticating.py`: Janssen, tapón de Darnell–Mol, fusión de Tadmor, canal de fundido y punto de operación con el cabezal; ejemplo `examples/Example_Plasticating_Extruder.py`, `Test/test_plasticating.py`). **Queda D4d:** elementos 3D de transporte y de amasado de doble husillo con potencia y par frente a referencias publicadas | **hecha 2026-12-06 salvo D4d** (`docs/fisicas/extrusora.md`, `Test/test_extruder.py`) |
| D5. Marco rotatorio con inercia (MRF/SRF) | Formulación en velocidad absoluta (`ff.addRotatingFrame`): la convección con `u − Ω × r` y `ρ Ω × u` (Coriolis y centrífuga) en una zona de elementos o en todo el dominio, sin condición en el borde de la zona. Rodete sin mallar en reposo en el marco (`frame.body`). Par de las reacciones (`ff.boundaryTorque`). Malla de tanque con pala (`StirredTank.PaddleTank`). Correlaciones de potencia de Nagata y Kamei. Validación: sólido rígido, Couette en tres marcos, solución manufacturada, rodete inmerso frente a mallado, número de potencia de una pala 3D frente a las correlaciones. Ejemplo `examples/Example_Stirred_Tank_MRF.py` | **hecha 2026-12-06** (`docs/fisicas/marco_rotatorio.md`, `Test/test_rotating_frame.py`) |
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
* Precisión en los elementos cortados (estudiada en D4): ver las notas de D4.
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

## Notas de diseño de D4

* **Filtración por el interior de las piezas.** Con C = 100 en todo el interior, una pieza es un medio poroso de permeabilidad `h²/C`. En
  la sección de doble husillo, con 100 bar a través de las crestas y la malla gruesa dentro de los husillos, la masa los atravesaba y se
  perdía un tercio de la potencia, sin bajar al afinar las holguras. Los elementos con todos sus nodos a más de un elemento dentro
  (`φ < −h`) llevan ahora `interior_penalty = 1e4`; la banda de la pared sigue con C = 100. Frente a mallas ajustadas: rotor de Booy en barril
  redondo −2.2 % (antes −3.2 %), par de husillos −9.2/−5.5/−3.8 % con 0.30/0.20/0.14 mm (antes −34 %). Las cifras de D1–D3 se rehicieron.
  Las medidas de convergencia que se habían anotado en D1 y D2 (7125, 7824, 8471 W/m) no eran las del código: daba 7125, 7327, 7442.
* **Fracción de volumen por subceldas** (`χ` media en subceldas de cada elemento cortado): Couette con Taylor-Hood −1.0 % → −0.2 %, pero
  P1 peor con C = 100 (necesitaría C ≈ 30), y en el doble husillo un 3 % más de potencia. No se adoptó: el error grande era la filtración.
* **Periodicidad** como ataduras de grados de libertad (`System._ties`, resueltas en cadena). El salto de presión necesita también la
  tracción `Δ n` en las caras esclavas, porque la presión entra sin derivar.
* **Canal del husillo** en el marco del husillo (Tadmor): las esquinas filete–barril son de la pared (si no, error de primer orden) y la
  potencia usa la velocidad real de los nodos del barril. `nonlinearTol` controla ahora también el Newton estacionario (antes 1e-10 fijo),
  porque el balance de energía con ley de potencia necesita un Newton más apretado.
* **D4d pendiente:** los elementos 3D de transporte y de amasado necesitan la periodicidad axial con giro (ya está) y referencias
  publicadas de potencia y par (datos del usuario o de la literatura) para compararlos.
* **D4e, modelo 1D de plastificación.** Zonas encadenadas en el marco del husillo con el canal plano: Janssen, Darnell–Mol (forma de
  placas, con el balance de fuerzas comprobado con vectores), Tadmor (lecho contiguo; la constante `Φ` deducida aquí y con `melting_scale`
  para calibrarla, porque no se pudo contrastar con el texto impreso) y el canal de Tadmor para el fundido. Se avanza `√(X H)` y no `X H`:
  su derivada es finita hasta que desaparece el lecho. La presión en la zona de fusión usa el canal entero: el charco solo con su ancho es
  singular al principio. Pendiente: temperatura del fundido (balance de energía 1D), zona de retardo, fuga sobre filetes, alimentación
  dosificada y fricción que dependa de T y P.

## Notas de diseño de D5

* **Velocidad absoluta y no relativa.** Con la relativa, la velocidad salta en el borde de una zona MRF y hace falta pasarla de un marco a
  otro. Con la absoluta el borde es invisible: solo cambian la velocidad que convecta y el término `ρ Ω × u`. Las condiciones de contorno
  siguen siendo las del marco inercial.
* **`u_f` como velocidad de malla.** La convección relativa tiene la forma del ALE (`(u − w)·∇u`), así que el SUPG, el τ y el LSIC la toman
  sin código nuevo. La diferencia está en `ρ Ω × u`, que el ALE no tiene: en el ALE los nodos se mueven y la derivada temporal en el nodo
  lo produce.
* **Zona por elementos (centroide).** El borde queda en las caras de la malla, como en los códigos comerciales. Una zona por puntos de Gauss
  haría un borde a escalones dentro de los elementos sin ganar nada, porque la formulación absoluta no necesita un borde preciso.
* **Correlaciones.** Nagata y Kamei se transcribieron de las tablas de Kato y colaboradores. El texto extraído de la de Kamei perdió las letras
  griegas; su colocación se comprobó con la concordancia con Nagata (8 % en laminar, 3 % a Re = 10).
