# Plan: revisar y ajustar las limitaciones de cada física

Origen: las secciones «Limitaciones y puntos a revisar» de `docs/fisicas/*.md`, los «Pendiente» de `ESTADO.md`, `PLAN_ETAPA17.md`,
`PLAN_INYECCION.md`, `PLAN_MULTIFASE.md` y `PLAN_SOPLADO.md`. Orden: de la física más simple a la más compleja, porque cada nivel
reutiliza al anterior y un error en la base contamina todo lo de arriba.

## Reglas de trabajo (para todos los bloques)

1. **Verificar antes de arreglar.** Varias limitaciones documentadas pueden estar ya resueltas (el doc se escribió antes). Primer paso de
   cada bloque: comprobar en el código si sigue siendo cierta y actualizar el doc si no.
2. **Clasificar cada punto** en una de cuatro: *error* (corregir), *hueco* (implementar), *decisión de diseño* (documentar y dejar) o
   *límite del modelo* (no es de la implementación; dejar anotado).
3. **Cada arreglo lleva su prueba** con referencia independiente (solución exacta, otro solver o `solve_ivp`), como el resto del proyecto,
   y una línea en `ESTADO.md`.
4. **Un commit por bloque**, con la suite del bloque y de las físicas que lo usan en verde (`.venv/Scripts/python.exe`).
5. Lo que sea solo *decisión de diseño* o *límite del modelo* se cierra con una frase en el doc; no consume esfuerzo de código.

## Bloque 0. Higiene de API y documentación (sin física nueva)

Es la parte barata y evita que lo demás se apoye en cosas engañosas.

| Punto | Clase | Acción |
|---|---|---|
| `ht.Pe` se calcula con `vel = 1.0` y no refleja `setVelocity` | error | calcularlo al resolver, o quitarlo |
| `ht.F_const` solo por atributo, sin `setSource` | hueco | añadir `setSource` como en `mt` y probarlo |
| Cabecera de `MassTransfer` dice «Heat transfer» | error | corregir el comentario |
| `Darcy.setViscosity` convierte con `float` | hueco | aceptar función, o dejar error claro |
| `Mesh.checkBoundaries` usa `EpP` solo en `line` | error | generalizar o retirar |
| `setElementShapeFunction` residual; scripts exploratorios (`test_ilu.py`, `test_lagrange.py`, …) mezclados con pruebas | decisión | mover a `Test/manual/` |
| Imports sin uso en todos los módulos | error | limpiar |
| `Example_Filling_NonIsothermal.py` descrito como no rastreado | error | verificar estado en git y actualizar `llenado_hele_shaw.md` |
| Acoplamientos: campo repetido solo falla al leer `var`; atributos homónimos entre partes | hueco | validar al construir `Model`; error si el atributo es ambiguo |

Hecho cuando: `run_tests.py` pasa, y las secciones 7 de calor, masa, Darcy y acoplamientos ya no listan estos puntos.

**Estado: hecho el 2026-11-29** (sin commit). `Darcy.setViscosity` quedó como número con error claro (decisión, no función). El ejemplo `Example_Filling_NonIsothermal.py` sí estaba en git (`examples/`). Los imports sin uso eran solo dos (`sim_logger` en `MoldFilling`, `spla` en `Solvers`); el resto de la lista de `ESTADO.md` ya estaba limpio.

## Bloque 1. Calor y masa (la física más simple)

| Punto | Clase | Acción |
|---|---|---|
| Una sola difusividad escalar por especie: sin tensor | hueco | tensor de difusión (anisotropía); prueba con solución manufacturada rotada |
| Misma velocidad de convección para todas las especies | hueco | opcional: velocidad por especie (migración, sedimentación) |
| Reactivo truncado a 1e-12 para órdenes no enteros: se pierde derivada | hueco | regularización suave (`softplus`) con derivada correcta; probar con Newton y diferencias finitas |
| Calor de reacción solo si la T se da por nombre | decisión | documentar |
| Calor-masa sin `ρ Cp(T)` ni captura de choques | hueco | `ρ Cp(T)` primero; captura de choques solo si algún caso lo pide |
| Varios estados estacionarios (ignición) | límite | continuación en parámetro como utilidad, documentar |
| Unidades no impuestas | decisión | documentar |

Hecho cuando: tensor de difusión y `ρ Cp(T)` con prueba exacta, y el truncado ya no pierde la tangente.

**Estado: hecho el 2026-11-29.** Quedan fuera, como decisión: velocidad por especie (no hay caso que la pida), captura de choques, y `ρ Cp(T)` con SUPG o con velocidad de un campo de flujo (se rechaza con error). El tensor es constante, no depende de la posición.

## Bloque 2. Darcy

| Punto | Clase | Acción |
|---|---|---|
| Solo presión lineal | hueco | variante cuadrática (T6/Q9) y comparar la conservación local de masa |
| `κ` fijo (sin `κ(p)` ni `κ(deformación)`) | hueco | `κ(p)` como ley derivable con `jax`, con Newton; prueba 1D exacta |
| Velocidad nodal por proyección L² sin conservación local | hueco | recuperación conservativa (flujo de Raviart–Thomas o proyección con restricción), si el postproceso lo necesita |

Hecho cuando: Darcy cuadrático con orden de convergencia medido y `κ(p)` validada contra la solución 1D.

**Estado: hecho el 2026-11-29.** La presión cuadrática no era un hueco: T6/Q9 ya funcionaban (el tipo del campo es una etiqueta); se añadió la prueba de orden. `κ(p)` es isotropa (`setPermeabilityLaw`); `κ(deformación)` queda como decisión (necesita acoplar un desplazamiento). La velocidad nodal sí pierde masa (0.4 a 5 %), pero en vez de Raviart–Thomas se dio `outflow(aristas)`, exacto desde el residuo de Galerkin; la recuperación completa queda como decisión hasta que un postproceso la pida.

## Bloque 3. Reología y ajuste de parámetros

| Punto | Clase | Acción |
|---|---|---|
| Regularización de γ̇ mínimo: Cross y CrossWLF en 0, ley de potencia en 1e-3; tangente no acotada al pararse | error | estudio de sensibilidad y valor por defecto coherente para las leyes que se usan en empaque |
| CrossWLF fuera de T > T* es extrapolación | límite | aviso (no error) cuando se evalúa por debajo de T* |
| Convención de presión absoluta con `D3` | decisión | aviso explícito; prueba que lo detecta |
| Tait sin calor latente de cristalización ni `expansion()` con el salto | hueco | enlazar con `Crystallization.py` (ya lleva latente en Hele-Shaw): unificar para que el PVT y el calor usen la misma X |
| Deslizamiento solo en paredes alineadas con los ejes | hueco | generalizar `addBC_SlipLawEdges` a normal arbitraria |
| Leyes que adelgazan no convergen desde reposo | decisión | arranque automático desde newtoniano como opción |
| Ajuste: desviaciones estándar subestimadas; `D1`, `D2`, `A1` mal determinados; `α`, `ε` solo con cortadura; espectro mal planteado | hueco | intervalos de confianza por *bootstrap* o perfil de verosimilitud; fijar `D2` con `Tg`; probar con datos reales (falta DSC y reometría del material) |

Hecho cuando: el ajuste se prueba con datos medidos (no sintéticos) del PEAD o iPP del usuario, y el calor latente de Tait/cristalización está en un solo sitio.

**Estado: hecho el 2026-11-29 salvo lo que necesita datos.** Hecho con las hojas de datos del usuario (8 curvas de viscosidad y un pVT, `Test/data/fichas/`, todos termoplásticos de moldeo, sin PEAD de soplado ni DSC): intervalos por *bootstrap* (cobertura medida 92 % para 90 %), avisos de identificabilidad, `gamma_min_for` (el valor por defecto sigue siendo 0: decisión), aviso por debajo de T* y aviso de presión absoluta con `D3`. Se confirmó que `fit_tait` reproduce el JSON del PP 30 GFC K1079. También hecho: deslizamiento y simetría en paredes de cualquier dirección (`System.tie_dofs`, exacto a 1e-14 en 2D y 3D). Medido y dejado como decisión: el arranque automático desde newtoniano no ayuda (32–47 iteraciones frente a 31) y el calor latente del Tait ya comparte la X con la densidad en Hele-Shaw y en el soplado. Pendiente, por falta de datos: fijar `D2` con `Tg` (no hay Tg en estas hojas), perfil de verosimilitud, `α`/`ε` solo con cortadura y espectro (faltan reometría oscilatoria y DSC del material).

## Bloque 4. Flujo de Stokes y Navier–Stokes

| Punto | Clase | Acción |
|---|---|---|
| Compresible solo en plano y con Taylor–Hood | hueco | extender a axisimétrico y 3D (el empaque 3D lo necesitará) |
| τ de SUPG/PSPG congelada en la tangente: Newton más lento en casos convectivos | hueco | tangente completa opcional; medir iteraciones |
| `setVelocity` deshabilitado y `rho = 0` por defecto | decisión | mensajes de error mejores |
| `setGradDiv` costó precisión en Kovasznay (balance de energía del codo) | hueco | revisar si se puede calibrar γ automáticamente |

Hecho cuando: compresible en axisimétrico y 3D con la prueba de empaque isotermo del 2D reproducida.

**Estado: hecho el 2026-11-29.** El 3D compresible ya funcionaba (`test_3d_polymer.py`); faltaba el axisimétrico: `div u` lleva `u_r/r` y la ecuación radial el término de aro `-2/3 μ div u / r` (también en la tangente de la viscosidad). Reproducido el 2D: tubo estacionario frente a la lubricación de Hagen–Poiseuille (3.7e-5 de `p_in`), empaque frente a la serie de difusión con `D = R²/(8 μ κ)` (2e-3 al inicio, 2e-5 al final), densidad constante = grad-div (1e-15) y tangente frente a diferencias finitas. τ congelada: medida, Newton converge en 4, 6 y 9 a 10 iteraciones a Re = 10, 100 y 400 desde reposo: no es una limitación. `setGradDiv` automático: decisión (sigue opcional, el costo en precisión está medido); mensajes de `setVelocity` y de la densidad nula ahora dicen qué hacer.

## Bloque 5. Turbulencia (pausa de `PLAN_ETAPA17.md`)

| Punto | Clase | Acción |
|---|---|---|
| SST no cierra en Q9/T6 fuera del canal (placa, escalón); hoy solo Q4 | hueco | punto 1 de la pausa: diagnosticar (¿estabilización de `ω`, `ln ω`, escalado?) |
| Sin difusividad turbulenta de calor y especies | hueco | punto 2: número de Prandtl/Schmidt turbulento como opción, con validación propia (canal con calor, Kader) |
| Sin funciones de pared (exige y⁺ < 1) | hueco | ley de pared como opción para mallas gruesas |
| SA sin transición (`f_t2`) | hueco | solo si un caso la necesita |
| SST −3 a −4 % de `U_c` frente a DNS | límite | documentado |
| Distancia a la pared con error O(h²) en curvas | error | distancia a la geometría real (por ejemplo, vía el CAD de gmsh) |
| Constantes fijas en `Turbulence.py` | hueco | exponerlas como parámetros |
| `coupleFlow` olvidado deja el modelo sin efecto sin avisar | error | aviso o error |

Hecho cuando: placa y escalón cierran con SST en Q9/T6 y el canal con calor reproduce una correlación.

**Estado: hecho en parte el 2026-11-29.** Hecho: difusividad turbulenta de calor y especies (`setTurbulentTransport`, canal con calor frente a Kader a 4–11 % fuera de la zona amortiguadora, calor = especies a 6e-14), constantes de SA y SST como parámetros (`setConstants`; κ baja y la velocidad central sube 1.55 frente a 1.58 de la ley logarítmica), aviso de `coupleFlow` olvidado, y distancia a pared en aristas cuadráticas (10 veces menos error). Decisión: funciones de pared (cambian la formulación y piden una pared con $y^+$ en la capa logarítmica; el modelo resuelve la subcapa), `f_t2` de SA (ningún caso lo pide) y la distancia a la geometría real del CAD. SST en cuadráticos fuera del canal: sigue sin cerrar (placa Q9: el residuo se queda en `ln ω` y `k` en el arranque de la capa límite; los puntos de quiebre no son la causa, medido); es un trabajo aparte.

## Bloque 6. Viscoelasticidad

| Punto | Clase | Acción |
|---|---|---|
| Solo Taylor–Hood; sin Crank–Nicolson | decisión | dejar; documentar |
| Condición de entrada = flujo homogéneo desarrollado | hueco | entrada con longitud de desarrollo o perfil precalculado |
| Difusión artificial cambia la solución | límite | informe automático del efecto (re-solución con `c = 0` en una malla gruesa) |
| Validación frente a Alves (2003) pendiente; soluciones falsas a Wi alto | hueco | opciones 5–6 del documento de pausa; continuación en Wi |
| Hinchamiento solo estimado (Tanner) en la contracción | hueco | ya existe `FreeSurface`; acoplarlo a la contracción viscoelástica |
| Giesekus 0 < α ≤ 1/2 | límite | aviso fuera de rango |

Hecho cuando: contracción 4:1 de Alves con las longitudes de remolino dentro del rango publicado.

**Estado: hecho el 2026-11-29.** Dos puntos del plan estaban desactualizados: la validación frente a Alves 2003 ya estaba hecha (`Test/manual/contraction_alves.py`: con h/16 y Wi ≤ 2, `X_R` a ≤ 0.33 % y `u máx.` a ≤ 0.22 % de las tablas) y el hinchamiento viscoelástico real ya se calcula con `FreeSurface` sobre `ve` (Giesekus hasta Wi = 3). Hecho ahora: entrada con valores explícitos de `b` (`addBC_InflowEdges(values=...)`, frente al arranque de cortadura simple, segundo orden), informe del efecto de la difusión artificial (`diffusionEffect`) y aviso de Giesekus fuera de 0 ≤ α ≤ 1/2 y de PTT con ε < 0. Decisión: solo Taylor–Hood y sin Crank–Nicolson. Límite medido, no resuelto: el Wi máximo de la contracción baja al refinar (3.5, 4.475 y 2.425 con h/4, h/8 y h/16), como en la literatura con SUPG.

## Bloque 7. Malla móvil y superficie libre estacionaria

| Punto | Clase | Acción |
|---|---|---|
| Calidad como razón del jacobiano (no mide forma) | hueco | añadir ángulo mínimo / razón de aspecto |
| Matrices de elemento densas `nel × 81 × 81` en hex27 | hueco | ensamblado por bloques |
| No mueve superficies en el espacio (láminas) | límite | documentar |
| `FreeSurface`: sin tensión superficial ni gravedad (las tiene `MovingFreeSurface`) | decisión | marcar cuál usar y cuándo |
| `FreeSurface` sin reintento ante fallo, sin criterio de relajación | hueco | reintento automático con relajación menor |
| `FreeSurface3D`: sección estrellada; superficie libre total; fuga de memoria (31 GB en 27 iteraciones) | error | **la fuga primero**: perfilar las cachés de `moveNodes` |

Hecho cuando: la fuga de memoria tiene causa y arreglo, y la malla móvil puede remallar en 3D (hecho: `remesh_3d`).

**Estado: hecho en parte el 2026-11-29.** Hecho: la fuga de `FreeSurface3D` tiene causa (ciclos de referencias sistema ↔ términos que retienen matrices grandes hasta que llega el recolector; no eran las cachés de `moveNodes`) y arreglo (`Model._discard_system`: +210 MB por iteración a memoria plana); reintento automático con relajación menor en las tres superficies libres; calidad de forma (jacobiano escalado y razón de aspecto, 2D y 3D); ensamblado del pseudo-sólido por bloques (204 a 59 MB); documentado cuál superficie libre usar (`FreeSurface` o `MovingFreeSurface`) y que no se mueven superficies en el espacio. Remallado 3D hecho (`remesh_3d` con `locate`/`transfer` en 3D, `Test/test_remesh_3d.py`; ver `docs/fisicas/malla_movil.md`, sección 5). Pendiente en `FreeSurface3D`: la sección estrellada y la superficie libre total.

## Bloque 8. Llenado Hele-Shaw, inyección y empaque

| Punto | Clase | Acción |
|---|---|---|
| Elementos lineales; no es un `physics`; sin axisimétrico | decisión | documentar; axisimétrico solo si hay un caso (cono de bebedero) |
| Frente a un volumen de control; el frente avanza un nodo por paso (11 min en un cuarto de disco) | hueco | varios nodos por paso (`fill(batch=...)` ya existe: ampliar y medir el error del frente) |
| Fluidez con `|∇p|` medio de un punto | límite | medir el efecto con malla fina |
| Aire sin presión ni burbujas | hueco | venteo parcial / aire comprimible (también lo pide la soldadura en multifase) |
| Ruido del 2 % de ciclo a ciclo por los lotes del frente | error | relacionado con el punto anterior |
| `cp` y `k` con T, molde con conducción propia, entradas por presión | hueco | los dos primeros son baratos |
| Cristalización inducida por flujo; `cp` con X | hueco | modelo de aumento de nucleación por cortadura |
| Orientación de fibra con `max_strain` lento (45 s en 60 nodos) | hueco | rendimiento |
| Perfil de empaque por etapas, alabeo con contracción por capa | hueco | enlaza con el bloque 10 |
| DSC y PVT del material propio | datos | pedir al usuario |

Hecho cuando: el frente multinodo da el mismo tiempo de llenado a 0.5 % y el ruido de ciclo baja de 2 % a menos de 0.5 %.

**Estado: hecho en parte el 2026-11-30.** El frente multinodo ya cumplía: los tiempos de llenado con `batch` quedan a 0.37 % (rms) del nodo a nodo. El ruido de ciclo **no era de los lotes**: la presión máxima es idéntica con `batch` 0, 0.1 y 0.5 y salía cuantizada en escalones de 1.2 % porque la capa congelada se cortaba por celdas enteras (12 celdas en el medio espesor); con `setThermal(smooth_freeze=True)` (fracción de celda, temperatura lineal entre centros y extrapolada a la pared) la rugosidad baja de 4.6 % a 0.001 % y el error de la fluidez frente a una losa exacta de 37 % a 5.5 % (12 celdas, segundo orden). Hechos también `cp(T)` y `k(T)` (frente al método de líneas, 0.25 K) y la orientación de fibra en `jax` (igual a `numpy` a 2e-16, 5 a 10 veces más rápida: 223 mil estados de 47 s a 4.7 s). Decisión: elementos lineales, no es una `physics` y sin axisimétrico (solo si aparece un caso: el cono del bebedero). Pendiente: aire comprimible y venteo parcial, `cp` con la cristalinidad, cristalización inducida por el flujo, empaque por etapas y alabeo con contracción por capa (bloque 10) y los datos DSC y PVT del material propio.

## Bloque 9. Llenado multifase (conjunto de nivel + Navier–Stokes)

| Punto | Clase | Acción |
|---|---|---|
| Error de primer orden por el promedio en la pared (frente +8 % con 10 elementos) | error | refinar el promedio; medir contra Hele-Shaw |
| La pared moja mal (la capa de aire lubrica, −15 %) | error | condición de pared coherente con el transporte |
| `viscous_projection = False` pierde precisión de presión | hueco | recuperar el esfuerzo con un método estable |
| Aire atrapado incompresible, sin respiradero | hueco | compresible o venteo local |
| Sin comparación con Hele-Shaw ni con la literatura | hueco | pieza de referencia (carcasa de Cadmould: ver `cadmould-reference-carcasa`) |
| Soldadura sin referencia ni temperatura | hueco | con la comparación anterior |
| M3 (interfaz ALE de dos fluidos) | hueco | solo si M4 no basta |

Hecho cuando: la carcasa de Cadmould se compara con el multifase y con Hele-Shaw, con el error de cada uno medido.

**Estado: medido, sin cumplir el criterio (2026-11-30).** El error de la pared no se corrigió: es de primer orden y se midió (el flujo ve +3.2 % de fundido de más con 12 elementos y +1.7 % con 24; `MoldFilling.wall_excess()` lo informa), y un cuarto intento (transportar con la velocidad tangencial de la primera capa interior) empeora (pendiente +5.5 %, exceso 6.0 % con 10 elementos). Hallazgo nuevo: con 8 a 10 elementos de alto la curva presión–frente no es lineal (pendiente por tramos de −41 % a +27 %), y el +2.2 % que se citaba era un ajuste global afortunado (+3.2 % en realidad); hace falta 12 o más. La comparación de la carcasa con el multifase no es abordable hoy (millones de elementos 3D, térmico 3D no fiable); con Hele-Shaw ya existe. Decisión: aire atrapado y venteo parcial, `viscous_projection = False` (en 3D el esfuerzo recuperado rompía la invariancia en z) y la interfaz ALE de dos fluidos (M3, solo si el multifase de mezcla no basta).

## Bloque 10. Soplado, alabeo y cristalización en la pared (la más compleja)

| Punto | Clase | Acción |
|---|---|---|
| Soldadura de la costura como línea (no franja aplastada) | hueco | franja entre cuchillas |
| Membrana sin rigidez a flexión: el material amontonado en las orejas no se representa | límite | valorar elemento de lámina/sólido en esa zona |
| Fluencia después de expulsar | hueco | S6 pendiente |
| Recuperación de la orientación (hoy un parámetro) | hueco | modelo en lugar de parámetro |
| Módulo del sólido con T y cristalinidad | hueco | S6 pendiente |
| Datos de PEAD medidos | datos | pedir al usuario |
| Espesor medido de una botella o bidón para validar S5 | datos | pedir al usuario |

Hecho cuando: el espesor de una botella real y su alabeo se reproducen dentro de una tolerancia acordada.

## Orden de ejecución propuesto

1. **Bloque 0** y verificación de todos los puntos (media jornada).
2. **Bloques 1 y 2** (calor, masa y Darcy): pequeños e independientes.
3. **Bloque 3**: lo que más afecta a todo lo de procesamiento (reología, Tait, latente).
4. **Bloque 4** y **bloque 5**: flujo y turbulencia; el 5 lleva la deuda de SST de la pausa.
5. **Bloque 6**: viscoelástico (necesita 4 y 3).
6. **Bloque 7**: malla móvil y superficie libre; empezar por la fuga de memoria.
7. **Bloques 8 y 9**: llenado; dependen de 3, 4 y 7.
8. **Bloque 10**: soplado.

## Decisiones para el usuario

- ¿Se aborda la deuda de SST en cuadráticos y la difusividad turbulenta (bloque 5) antes de volver al viscoelástico, como quedó en la pausa?
- ¿Qué materiales reales hay (reometría, PVT, DSC, espesores medidos)? Sin esos datos, los bloques 3, 8 y 10 solo pueden cerrarse hasta cierto punto.
- ¿Se prioriza la fuga de memoria de `FreeSurface3D`, por limitar el tamaño de los casos 3D?
