# Plan: simulación multifase

Escrito el 2026-11-22 sobre `test-branch` (commit `2a38b15`). Foco de aplicación heredado: **procesamiento de polímeros** (llenado de molde fundido–aire,
coextrusión, mezclas, burbujas/espuma como caso secundario). Se leen primero `docs/ESTADO.md`, `docs/PLAN_MALLA_MOVIL.md`, `docs/PLAN_3D.md` (fase 6) y
`docs/fisicas/superficie_libre.md`.

## Punto de partida (lo que ya existe)

| Pieza | Dónde | Sirve para |
|---|---|---|
| Flujo incompresible Q1/P1 (PSPG) y Taylor–Hood, 2D, axisimétrico y 3D; transitorio BDF2; no newtoniano Cross–WLF; calor acoplado | `FluidFlow.py` (`ff`), `Rheology.py` | el solver monofásico de cada fase |
| Leyes de viscosidad con **cualquier campo escalar** como segundo argumento (`setViscosityLaw(ley, temperature='nut')`) | `FluidFlow.py` | `μ(φ)` sin tocar el flujo |
| Convección monolítica de un campo por la velocidad calculada, con SUPG y bloques cruzados | `FieldConvectionTerm` (`Physics.py`) | transporte de `φ` o de la concentración |
| Superficie libre transitoria con ALE: tensión superficial, gravedad, línea de contacto, remallado 2D | `MovingFreeSurface.py`, `MeshMotion.py`, `ALE.py`, `Remesh.py` | **seguimiento de interfaz** (interfaz que coincide con la malla) |
| Llenado de molde fundido–aire en plano medio (frente por volúmenes de control) | `HeleShaw.py` | referencia para validar el llenado multifase |
| Fuerza de membrana de tensión superficial (`addBC_FreeSurfaceEdges`, `_surface_tension_matrix`) | `FluidFlow.py` | tensión superficial en cualquier método |
| Boussinesq y flotación | `setBoussinesq` | primer acoplamiento de densidad variable |

Lecciones ya registradas que condicionan el diseño:

1. En `HeleShaw.py` un **conjunto de nivel con salto de viscosidad de 10⁴** y velocidad de mezcla no fue fiable (frente 1.5 % lento o 4.6 % rápido según
   cómo se reconstruía la velocidad en los elementos cortados). No se puede copiar tal cual: hay que tratar el salto de propiedades con cuidado.
2. En polímeros el aire es casi inviscido y la tensión superficial es despreciable frente a la viscosa (Ca ≫ 1): el aire se comporta como **vacío con
   presión de venteo**, no como un segundo fluido que haya que resolver. Esto abre un atajo (etapa M4).
3. Sin tipos de elemento mixtos ni presión discontinua en una interfaz conforme: el seguimiento de interfaz con salto de presión (γκ) exige duplicar los
   grados de presión en la interfaz o presión discontinua por elemento. Es el riesgo principal de la etapa M3.

## Decisiones propuestas (a confirmar)

| Tema | Propuesta | Motivo |
|---|---|---|
| Método principal | **Captura de interfaz con conjunto de nivel conservativo** (`φ ∈ [0, 1]`, tipo Olsson–Kreiss) en malla fija, con reinicialización por EDP | cambia de topología (soldaduras, fusión, rotura), 3D directo, reutiliza `FieldConvectionTerm` y la malla fija |
| Método de contraste | **Seguimiento de interfaz ALE** con lo ya hecho (`MovingFreeSurface`), extendido a dos fluidos | exacto para saltos de viscosidad altos y sin difusión de interfaz; sirve de referencia y de respaldo si el conjunto de nivel falla con saltos de 10⁴ |
| Propiedades | `ρ(φ)` lineal, `μ(φ)` armónica (o geométrica) sobre un Heaviside suavizado de ancho ~1.5 h; ambas opciones expuestas | la armónica se comporta mejor con saltos grandes |
| Tensión superficial | forma débil de la fuerza de membrana `∫ γ (I − n⊗n):∇v δ_ε` (sin curvatura explícita) | evita calcular `κ` por derivadas segundas; mismo enfoque que la membrana de `FreeSurface` |
| Llenado de molde | aire como **vacío** (`p = p_venteo`) mediante dominio activo por `φ`, no como fluido | evita el salto de 10⁴; ver M4 |
| Fuera de alcance | compresibilidad del aire atrapado, cambio de fase, bicomponente con reacción, LES | decidir más adelante |

## Etapas

Cada etapa lleva pruebas (`Test/test_multiphase_*.py`, registradas en `run_tests.py`), documentación (`README.md`, `docs/ARQUITECTURA.md`,
`docs/ESTADO.md`, esta página) y petición de commit.

| Etapa | Contenido | Validación |
|---|---|---|
| **M0. Mezcla miscible (sin interfaz)** | `Model(psc=[ff, mt])` con `μ(c)` por ley de viscosidad y `ρ(c)` en la inercia; comprobar que la densidad variable es consistente con `∇·u = 0` (si no, añadir el término de transporte de `ρ`) | Couette y Poiseuille de dos capas (exactos con viscosidad por tramos, difusión pequeña); coextrusión en canal: perfil de interfaz frente a la solución de dos capas; conservación de masa de cada especie |
| **M1. Núcleo del conjunto de nivel** | `Source/Physics/LevelSet.py`: transporte con SUPG (`FieldConvectionTerm`), reinicialización conservativa (pseudo-tiempo), Heaviside suavizado, `ρ(φ)` y `μ(φ)`, normal y curvatura recuperadas por parches (`Discretization.recovery`); salida VTK y campos derivados (`phi`, `interface`) en `Post_processing` | Zalesak (disco rotatorio) y torbellino con inversión temporal: pérdida de área y error de forma frente al tiempo y a h; orden de convergencia de la interfaz |
| **M2. Dos fluidos con tensión superficial** | acoplamiento `ff` + `LevelSet` monolítico o por pasos (decidir con una medida); fuerza superficial débil; gravedad; presión de referencia; 2D, axisimétrico | gota estática: salto de Laplace y **corrientes espurias** (Ca·Re de la velocidad residual); oscilación de Rayleigh frente a la ya validada con ALE (0.3 %); burbuja ascendente de Hysing et al. (casos de referencia 1 y 2: tomar los valores de la fuente, no de memoria); Rayleigh–Taylor |
| **M3. Seguimiento de interfaz ALE de dos fluidos** | extender `MovingFreeSurface` a una interfaz fluido–fluido: dos regiones (`mesh.regions`), salto de tensión, presión discontinua en la interfaz (duplicar DOF de presión en sus nodos o P0 por elemento adyacente), remallado 2D existente | misma gota y burbuja que M2: los dos métodos deben coincidir; viscosidad 10⁴ entre fases (aquí es la prueba que M2 puede no pasar). **Puerta de decisión:** si M2 falla con 10⁴ y M3 no, el llenado se hace por M4 y M3 queda para fluidos de viscosidad comparable |
| **M4. Llenado de molde fundido–aire** | dominio activo: el sistema se resuelve en los elementos con `φ` por encima de un umbral, con presión de venteo en la frontera libre (tracción normal impuesta de forma débil o de Nitsche) y la velocidad extendida al exterior; frente transportado con el conjunto de nivel; paredes con deslizamiento o no deslizamiento; flujo fuente (caudal) en la entrada | cavidad delgada plana frente a `HeleShawFilling` (presión de entrada, tiempo de llenado, forma del frente); **flujo de fuente** (*fountain flow*) en un canal frente a la solución de referencia de la literatura y a la temperatura del frente del Hele-Shaw; conservación de masa; soldadura de dos frentes |
| **M5. Térmica y reología de polímero** | convección de `T` con `μ(γ̇, T)` Cross–WLF solo en el fundido, calentamiento viscoso, capa congelada por umbral, pared a `T` fija o con coeficiente | los de `HeleShaw` térmico (perfil de `T(z)`, capa congelada); balance de energía; comparación con `Ejemplo_Llenado_Carcasa_Canal_Frio` en una sección gruesa |
| **M6. 3D** | M2 y M4 en 3D (`tet10`/`hex8`), reinicialización y recuperación por parches 3D; solver de punto de silla de `IterativeSolver` | burbuja ascendente 3D y llenado de una caja gruesa frente a `HeleShaw` y a M4 en 2D; escalado de coste por nodo |
| **M7. Opcional** | campo de fase (Cahn–Hilliard) para mezclas inmiscibles y coalescencia; línea de contacto dinámica en el método de captura; Marangoni; bicomponente | decidir al cerrar M6 |

**Orden elegido (2026-11-22, prioridad: llenado de molde): M1 → M4 → M5 → M6.** M1 da el transporte de `φ` que M4 necesita. M2 (tensión superficial entre dos
fluidos) no es necesaria para el llenado, porque la tensión superficial es despreciable frente a la viscosa; se pospone, igual que M0 (mezclas) y M3
(ALE de dos fluidos). M3 solo se recupera como plan B si el dominio activo de M4 no cierra los casos de validación (p. ej. el flujo de fuente).
M1 se acota a lo que M4 usa: transporte con SUPG, reinicialización y recuperación de la normal; las propiedades `ρ(φ)`, `μ(φ)` y la tensión superficial quedan para M2.

## Cómo implementarlo con eficacia

- **Medir antes de decidir:** en M2, correr la burbuja de Hysing y una gota con `μ₁/μ₂ = 10²` y `10⁴` con el conjunto de nivel y con ALE; el resultado
  fija la puerta de M3 en lugar de suponerlo.
- **Reutilizar:** el transporte de `φ` es `FieldConvectionTerm` (SUPG, tangente automática, ALE ya soportado); las viscosidades por ley ya aceptan un campo
  escalar; la fuerza de tensión superficial y `boundaryForce` se reaprovechan; el remallado y la transferencia de campos (`Remesh.py`) sirven para M3.
- **Un término nuevo del flujo se escribe en `FlowKernel.residual`** (su tangente sale por autodiff) y se mantiene la ruta numpy de referencia mientras exista.
- **Conservación de volumen** como diagnóstico permanente de cada prueba (pérdida relativa de área por paso); reinicialización conservativa o corrección
  global de masa si hace falta.
- **Pasos de tiempo:** el `dt` debe respetar el CFL de la interfaz (≈ h/|u|) además de la restricción capilar si no es semiimplícita; ya hay paso adaptativo BDF2.
- **Riesgos conocidos:** (1) saltos de 10⁴ en `μ` con interfaz difusa; (2) corrientes espurias de la tensión superficial (equilibrar discretamente
  fuerza y gradiente de presión); (3) presión discontinua en la interfaz con elementos continuos; (4) deriva de `φ` en el transporte con SUPG sin
  reinicialización.

## Convenciones de trabajo (las de este proyecto)

- Hablar en español. Implementar, validar y documentar; **pedir aprobación antes de cada commit; nunca push**. Informar con honestidad lo que no se logró y lo que no se verificó.
- Mensajes de commit en español sin acentos, con el `Co-Authored-By` que indique la sesión.
- Pruebas con `.venv/Scripts/python.exe run_tests.py`; `docs/` está en `.gitignore`: añadir con `git add -f docs/...`. Salidas generadas (`resultados_vtk`, `Logs`, `.vtu`) no se suben.

## Preguntas abiertas

1. ~~¿Prioridad?~~ Respondida: llenado de molde (M4).
2. ¿Se necesita 3D en esta ronda o basta 2D/axisimétrico? (M6 es el bloque más caro.)
3. ¿El aire atrapado y su compresión importan (venteo real)? Si sí, M4 pasa de «vacío» a «aire con presión» y reaparece el salto de viscosidad.

## Avance

- Plan escrito (2026-11-22); prioridad fijada en el llenado de molde (M1 → M4).
- **M1 hecha (2026-11-22): núcleo del conjunto de nivel.** `Source/Physics/LevelSet.py` (auxiliar, como `FreeSurface`): `advance` (Crank–Nicolson + SUPG, valor fijo
  en una entrada), `reinitialize` (Olsson–Kreiss con Heun; `dtau` 0.2 h, estable hasta ~0.4 h, diverge a 0.6 h), `march`, y diagnósticos (`volume`, `interface_length`,
  `thickness`, `normal`, `curvature`, `delta`). `Test/test_level_set.py` (9 pruebas). Resultados y decisiones:
  - Disco de Zalesak, una vuelta: L1/área 0.177 (32²), 0.140 (48²) en Q4 y 0.157 en T3; área a 0.3 %; espesor del perfil se mantiene en 0.95 eps.
  - **El recorte de `phi` a [0, 1] antes de reinicializar no es conservativo**: con él el área crecía +9 % en una vuelta (64²); sin él, −0.2 %. Por omisión no se recorta.
  - La reinicialización conserva la integral de `phi`, no el área nítida: de un perfil muy grueso a uno delgado la interfaz se desplaza (+0.3 % de longitud
    respecto del círculo del área conservada; con 3 eps de espesor inicial la diferencia sería de +4 %). Conviene inicializar con el espesor correcto.
  - **Sin hacer:** acoplar con la velocidad de un modelo `ff` (hoy la velocidad se da en cada paso), axisimétrico y 3D probados, mallas cuadráticas, paso adaptativo por CFL,
    solver iterativo para mallas grandes (hoy `spsolve` en cada paso), `rho(phi)`, `mu(phi)` y tensión superficial (M2).
- **M4a hecha (2026-11-22): llenado fundido–aire por mezcla (decisión cambiada: no «dominio activo» todavía).** `Source/Physics/MoldFilling.py`: `Phase` (campo `phi`
  fijado en la malla, `Model(psc=[ff, Phase])`), `MeltAirViscosity` (media armónica fundido–aire, con Heaviside afilado) y `MoldFilling` (Stokes casi estático en cada paso +
  transporte conservativo del frente). **Por qué se cambió el plan:** el dominio activo exige reconstruir la malla del modelo en cada paso (el `Model` y la `Mesh` son
  pesados) y resolver la tracción en un contorno que corta elementos, que es donde falló el intento de Hele-Shaw; la mezcla con aire de viscosidad 1e-3 la del fundido
  se resuelve con `ff` tal cual y permite medir antes de decidir. Resultados (rendija 2 × 0.5, 10 elementos de alto, aire 1e-3): pendiente de la presión en la entrada frente al
  frente a +2.2 % de la lubricación (12 μU/H²); ley de potencia n = 0.5 a +0.85 %; masa conservada a 1e-4; condición cinemática del frente (u − U e_x)·n con media 0.09 U (frente
  estacionario de flujo de fuente); aire 1e-2 da −6 %. `Test/test_mold_filling.py` (5 pruebas), `Test/test_level_set.py` (9). **Hallazgos que costaron:** (1) con media
  armónica y razón 1e-3 las colas de `phi` (1e-2 a 1e-3) ablandan el fundido: hace falta un Heaviside afilado (`sharpness = 3`); (2) la forma conservativa del transporte
  (`conservative=True`, término `phi div u`) es necesaria: la velocidad Q1/P1 con PSPG no es solenoidal y la forma advectiva perdía 3 % de masa; (3) **la pared:** u = 0 en ella
  impide que el transporte moje los nodos, y esa capa de aire pegada a la pared lubrica el flujo (presión −15 %); fijar `phi` de la pared tras cada paso crea fundido (+17 % de
  volumen), corregir con un desplazamiento global o atar los nodos dentro del sistema dio dedos de aire o ruido (±25 %). Se usa un `phi` de pared promediado solo para la
  viscosidad (`LevelSet.wall_average`) y el conjunto de nivel queda intacto: **error de primer orden**, el frente interior va un +8 % más rápido con 10 elementos de alto y
  +5 % con 20, porque el fundido de los nodos de la pared no entra en la integral de `phi`.
  **Sin hacer en M4:** comparación directa con `HeleShawFilling` (la pendiente de la lubricación es su límite newtoniano), forma del frente frente a una referencia de la literatura,
  línea de soldadura, cavidad con obstáculo, axisimétrico, aire atrapado/venteo parcial, elementos Taylor–Hood (solo Q1/P1 probado), razón de viscosidad menor que 1e-3,
  coste (≈ 0.1 s por paso en 400 elementos; el sistema se reconstruye en cada paso).
- **M5 hecha (2026-11-22): temperatura y reología de polímero en el llenado.** `MoldFilling` detecta el campo `T` del modelo (`Model(psc=[ff, ht, Phase])`, `ht.setVelocity('u')` con SUPG,
  `ff.setViscousHeating`) y en cada paso resuelve **de una vez** `u`, `p` y `T` (Euler implícito, flujo casi estático: solo `T` tiene derivada temporal) con el frente fijo, y luego mueve el
  frente. `MeltAirViscosity` pasa los campos previos a `phi` a la ley del fundido: `ff.setViscosityLaw(MeltAirViscosity(CrossWLF(...), reference=mu0), fields=('T', 'phi'))`. La
  conductividad es `k(phi)` (`ht.setConductivityLaw(..., depends_on=('T', 'phi'))`) y `rho Cp` es el del fundido en todo el dominio, así que el aire no enfría el frente. La capa congelada
  no necesita umbral: Cross–WLF a 50 °C da 1e9 Pa s. Resultados (rendija de 2 mm, ABS ilustrativo, 12 a 16 elementos de alto): gradiente de presión isotermo a +0.74 % de la integración exacta
  de la ley Cross–WLF; fundido adiabático conserva `T` a 1e-5 K en el frente; energía de la disipación viscosa a −2.75 %; gradiente de presión con paredes a 50 °C frente a `HeleShawFilling`
  (térmico, 20 celdas): +3.7 % con 12 elementos y +1.1 % con 16 a 5–8 mm; en los 2 a 5 mm junto a la compuerta +7 % (entrada del perfil parabólico y de la temperatura, que la lubricación no tiene).
  `Test/test_mold_filling_thermal.py` (4 pruebas, ~7 min). **Hallazgo:** la pendiente de la presión en la compuerta frente a la posición media del frente salía −6 % con una ley muy adelgazante
  aunque el gradiente local fuera exacto (+0.35 %): el frente no avanza como la longitud de fundido que ve la presión (error de la pared de M4a). Las pruebas térmicas comparan el
  gradiente local, no la presión de la compuerta frente al frente. **Sin hacer en M5:** `rho` y `Cp` variables con la temperatura o con `phi`, presión en la ley (`D3`), compresibilidad,
  cristalización, comparación de la forma del frente con Cadmould o con la carcasa de `Ejemplo_Llenado_Carcasa_Canal_Frio`, mallas graduadas hacia la pared (la capa térmica de 0.2 H
  se resuelve con 12 a 16 elementos) y coste (~0.5 s por paso con 1 400 elementos: la prueba térmica tarda 7 minutos).
- **M6 hecha en parte (2026-11-22): 3D con hexaedros.** `LevelSet` y `MoldFilling` funcionan en 3D (hex8, Q1/Q1 con PSPG) sin cambios de interfaz: caras de contorno
  (`boundary_faces`), `wall_average` y el transporte conservativo ya eran independientes de la dimensión. `Test/test_mold_filling_3d.py` (2 pruebas, 34 s): losa 2 × 0.5 × 0.1 con planos de
  simetría (la rendija 2D extruida): gradiente a −5.3 % de la lubricación con 8 elementos de alto (2D con 10: +1.1 %), masa 1e-3; conducto rectangular 0.5 × 0.3 con el perfil exacto de la
  serie de su flujo desarrollado: gradiente a −2.2 % del que da el caudal que entra (el perfil muestreado en los nodos lleva un 6 % menos que el exacto). **Hallazgos:**
  (1) `viscous_projection=True` (el esfuerzo recuperado por parches de PSPG) **rompe la invariancia en z** de la losa en 3D (u_x varía un 6 % entre planos con la solución inicial) y era 5 veces
  más lento (0.9 frente a 0.18 s por paso con 512 elementos): en 3D se apaga, a costa de la precisión de la presión de PSPG; (2) la **reinicialización amplifica el ruido de redondeo de los modos z**
  (1e-15 a 1e-2 en diez pasos) hasta saturar en unos pocos por ciento (la variación de `phi` entre planos de simetría llega a 4 %): sin reinicializar no aparece, y no lo quitan una normal fija
  durante la reinicialización, un `dtau` menor ni un espesor de reinicialización menor; **no está resuelto**, las pruebas solo acotan que no crezca (< 15 %).
  **Sin hacer en M6:** tetraedros y elementos cuadráticos (Taylor–Hood 3D), caja gruesa frente a `HeleShawFilling` o a una referencia de la literatura, térmico en 3D, curvatura 3D del conjunto de nivel
  (solo plana), escalado de coste (0.18 s por paso con 512 elementos, 0.31 con 960; el sistema se reconstruye cada paso) y la causa de la inestabilidad en z.
- **Pendientes de M1–M6 atendidos (2026-11-22).**
  - **Inestabilidad de la reinicialización en 3D: resuelta.** La causa no era la normal ni el paso: el transporte deja un sobreimpulso de `phi` en el fundido (1.04), donde `φ(1−φ) < 0`, y la
    normal (un vector unitario) es ruido donde `phi` es plano; el flujo de compresión `φ(1−φ)n` amplificaba los modos transversales (1e-15 a 1e-2 en diez pasos, ×100 por cada 5 pasos). Se
    corrigió con el coeficiente recortado a [0, 1] (`np.clip` solo en el flujo de compresión) y con la difusión tangencial del esquema original (`tangential_diffusion`, 1 en 3D, 0 en 2D, con
    `dtau` a la mitad). La losa 3D queda invariante en z a 1e-14 (antes 4 %) y su gradiente de presión pasó de −5.3 % a **−0.28 %**: el ruido costaba la precisión. Cambios que no sirvieron:
    normal fija durante la reinicialización, `dtau` menor, espesor menor, suavizar la normal (empeoró). En 2D el recorte movió la pendiente de la presión frente al frente de +1.1 % a +3.2 %
    (tolerancia de esa prueba a 5 %); la térmica salió igual o mejor (+2.65 % frente a Hele-Shaw).
  - **Axisimétrico: probado.** Tubo de radio 0.25 llenado por el eje (8 elementos en el radio): gradiente de presión a −0.24 % de Hagen–Poiseuille, caudal a −0.5 %, masa a 8e-5.
    `test_axisymmetric_tube`.
  - **Error de la pared (frente +5–8 %): sin resolver.** Se reintentó atar los nodos de la pared dentro del sistema con la reinicialización ya corregida: la capa de dos filas junto a la pared sigue estancada (frente
    en x ≈ 0.97 frente a 1.9 en el centro), así que no era ruido. Una malla graduada hacia la pared (cosenos) no se pudo evaluar con la medida de frente por filas (da velocidades sin sentido).
  - **Térmico 3D: probado a mano** (`Test/manual/mold_filling_3d_thermal.py`, 1 440 elementos, 187 pasos, 16 minutos: 5 s por paso con 23 iteraciones de Newton, no entra en `run_tests.py`). El gradiente de presión a 5–8 mm
    es −68.9 MPa/m, a −4.4 % del 2D extruido (−72.1) y a −1.8 % de Hele-Shaw (−70.2). **Sin explicar:** la temperatura máxima sale 258 °C frente a 240.7 °C del 2D con el mismo caso; no se investigó dónde.
  - **Siguen sin hacer:** línea de soldadura y cavidad con obstáculo, forma del frente frente a una referencia de la literatura, tetraedros y Taylor–Hood 3D, caja gruesa frente a una
    referencia, `rho(T)` y presión en la ley del fundido, razón de viscosidades menor que 1e-3, coste (el sistema se reconstruye en cada paso), `viscous_projection` en 3D (rompe la invariancia en z).
- **Línea de soldadura y obstáculo: hecho (2026-11-22).** `Test/test_mold_filling_weld.py` (1 prueba, 63 s): placa 2 × 1 con un agujero circular de radio 0.2 (malla de triángulos de gmsh, grupos
  `gate`, `vent`, `walls`, `hole`). El fundido se divide alrededor del agujero, las dos ramas se encuentran detrás y el aire de la estela, que no tiene salida (el único respiradero es el extremo),
  queda atrapado. Sin referencia de la literatura, se comprueba lo que impone la geometría: el caudal que pasa por encima del agujero y por debajo es 0.495 Q cada uno (0.5 exacto), el frente
  es simétrico respecto del eje (media 0.013 de `phi`; la malla no lo es), `phi` detrás del agujero 0.04 (bolsa de aire) y 0.72 en el eje más abajo (soldadura), masa a 5e-4. **Sin hacer:**
  ubicación de la soldadura frente a una referencia o un experimento, aire comprimible o venteo parcial (la bolsa se queda porque el aire es incompresible), temperatura en la soldadura.
- **Temperatura máxima del térmico 3D (258 frente a 240.7 °C): explicada en parte (2026-11-22).** En un caso 2D más grueso (10 elementos en la longitud por cada fila, ny = 8, frente a 6 mm) la
  temperatura máxima sale 273 a 279 °C **en el frente** (`phi` ≈ 0.5, a 4 a 5 mm de la compuerta), no en la capa de la pared: es calentamiento viscoso en la zona de mezcla de la interfaz, donde la ley
  armónica da una viscosidad intermedia y el corte del flujo de fuente es grande, y depende de la malla (240.7 °C con 12 elementos, 258 en el 3D de 12, 273 a 279 con 8). Es un artefacto de la
  mezcla; afecta a la temperatura de la punta del fundido, no al gradiente de presión, que sigue dentro del 5 % de Hele-Shaw. **No resuelto:** limitar la disipación al fundido (hoy `setViscousHeating`
  usa la misma `mu(phi)` de la mezcla) exige un cambio en `FlowKernel`. **Nuevo hallazgo:** el térmico 3D con 8 elementos en el espesor (1 280 elementos, `L = 8 mm`) **diverge** (desbordamiento de `|u|` y NaN
  tras unos pasos, el bucle de llenado no termina); con 12 elementos (`Test/manual/mold_filling_3d_thermal.py`) funcionó. Los dos casos no se pudieron comparar con la proyección viscosa de PSPG
  (el cálculo se detuvo). Hasta entender la divergencia el térmico 3D debe tratarse como no fiable.
