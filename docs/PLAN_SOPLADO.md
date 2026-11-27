# Plan: moldeo por extrusión-soplado

Escrito el 2026-11-23 sobre `test-branch` (commit `cc6b210`). Foco: **procesamiento de polímeros**, botellas, bidones y piezas huecas sopladas
desde un parison extruido. Se leen primero `docs/ESTADO.md`, `docs/fisicas/superficie_libre.md`, `docs/fisicas/viscoelasticidad.md` y
`docs/PLAN_INYECCION.md` (térmica de pared, molde y alabeo).

El proceso tiene cuatro etapas físicas: **(1)** extrusión del parison por un dado anular (hinchamiento y descuelgue por su peso), **(2)** cierre del
molde e inflado del parison con aire a presión hasta tocar la pared, **(3)** enfriamiento contra el molde frío y **(4)** contracción y alabeo
después de desmoldar. La etapa (2) es la que no existe en el código; las demás tienen piezas aprovechables.

## Punto de partida (lo que ya existe)

| Pieza | Dónde | Sirve para |
|---|---|---|
| Flujo de fundido newtoniano, Carreau, Cross–WLF y no isotermo; 2D, axisimétrico y 3D | `FluidFlow.py`, `Rheology.py` | flujo en el dado (etapa 1) |
| Viscoelasticidad multimodo (Giesekus, PTT lineal y exponencial) con la raíz de la conformación `c = b b`, en plano, axisimétrico (componente de aro) y 3D; desplazamiento WLF | `Viscoelastic.py` (`conformation_rate`, `conformation_law`) | hinchamiento del parison; la misma ley, sin convección, en la membrana (S3) |
| Hinchamiento estacionario por línea de corriente, validado (axisimétrico ≈ 1.127; viscoelástico hasta Wi = 3) | `FreeSurface.py`, `FreeSurface3D.py`, `ExtrudedDie.py` | hinchamiento del diámetro y del espesor del parison (S4) |
| Superficie libre transitoria con ALE, gravedad, tensión superficial y remallado 2D | `MovingFreeSurface.py`, `MeshMotion.py`, `ALE.py`, `Remesh.py` | descuelgue del parison colgando (S4) |
| Superficies en el espacio: elementos de menor dimensión que las coordenadas, con medida y gradiente tangencial | `Discretization` (`manifold`) | base de la malla de la membrana 3D (S5) |
| Columnas de calor a través del espesor por nodo, con coeficiente de contacto con el molde | `HeleShaw.setThermal`, `Warpage.cool_columns` | enfriamiento de la pared soplada (S3) |
| Molde como sólido conductor, canales de refrigeración, ciclo hasta el estado periódico | `Mold.py`, `Cooling.py`, `Cycle.py`, `MoldMesh.py` | molde del soplado (S3) |
| Cristalización de Nakamura con Hoffman–Lauritzen; PVT de Tait | `Crystallization.py`, `Rheology.TaitPVT` | contracción y propiedades finales (S3, S6) |
| Sólido elástico lineal con deformación inicial; punto más cercano de una superficie de triángulos | `Elasticity.py`, `Warpage.py`, `PartWarpage.py` | alabeo (S6); detección del contacto con el molde 3D (S5) |
| Leyes puntuales con tangente por diferenciación automática (JAX) | `PointwiseLaw.py`, `FlowKernel.py` | ley constitutiva de la membrana y su tangente |

Lo que **no** existe y es el núcleo del plan:

1. **Mecánica de grandes deformaciones.** `Elasticity` es lineal, de pequeñas deformaciones, y rechaza mallas de superficie.
2. **Carga de presión que sigue a la superficie** y control por volumen (el inflado libre tiene un máximo de presión).
3. **Contacto con un sólido rígido** (el molde) y su cierre.
4. **Dado anular** (dos superficies libres) y programación del espesor del parison.
5. **Datos de HDPE** (el polímero habitual del soplado): solo hay dos polipropilenos en `Source/data/materials`.

## Decisiones propuestas (a confirmar)

| Tema | Propuesta | Motivo |
|---|---|---|
| Modelo de la pared | **Membrana** (sin rigidez a flexión) en formulación lagrangiana total sobre la superficie media; incógnitas: la posición de los nodos | el parison es delgado (espesor/radio ≲ 0.1) y la flexión no gobierna el inflado; es el modelo estándar de la literatura de soplado y termoformado |
| Espesor | no es incógnita: `h = H λ₃`, `λ₃ = 1 / (λ₁ λ₂)` por incompresibilidad | el fundido es incompresible; tensión plana en la membrana |
| Primera geometría | **axisimétrica**: elementos de línea (2 y 3 nodos) en el plano r–z, con el estiramiento de aro `r / R` | barata, con soluciones exactas, y ya cubre muchas botellas y bidones |
| Avance | cuasi-estático (sin inercia) con **control de volumen**: el volumen encerrado es el dato y la presión su multiplicador de Lagrange; Newton monolítico | con presión impuesta el solver salta pasado el máximo de presión; el control de volumen lo atraviesa sin longitud de arco. Una ley de gas (presión de línea, restricción del pin de soplado) se añade después como ecuación más |
| Compresión | relajación de campo de tensiones (*tension field*): tensiones principales negativas a cero, con una rigidez residual pequeña | la membrana no resiste compresión y el Newton se queda sin rigidez en las zonas que arrugan (pellizco, bases) |
| Ley del material | S1: neo-Hookeana y Mooney–Rivlin; S3: viscoelástica multimodo con la ley de `Viscoelastic.py` (Giesekus/PTT/Maxwell convectivo superior) en marco lagrangiano, desplazada con T por WLF | la hiperelástica valida la cinemática con soluciones exactas; la viscoelástica es la que da el espesor real, porque el soplado dura décimas de segundo, del orden de los tiempos de relajación |
| Contacto | **adherencia**: un nodo que cruza la pared se proyecta sobre ella y queda fijo (Dirichlet) hasta el final del inflado | hipótesis habitual del soplado (el fundido caliente se pega al molde frío); evita fricción y penalización en la primera versión |
| Molde | superficie rígida: polilínea r–z en axisimétrico, triángulos de un STEP (gmsh) en 3D | el molde no se deforma; su térmica es la de `Mold.py` |
| Fuera de alcance de momento | soplado con estirado (ISBM, preformas de PET), inercia del parison, fricción, bitubo/coextrusión, espumas | decidir al cerrar S5 |

## Etapas

Cada etapa lleva pruebas (`Test/test_blow_*.py`, registradas en `run_tests.py`), documentación (`README.md`, `docs/ARQUITECTURA.md`,
`docs/ESTADO.md`, una página nueva `docs/fisicas/soplado.md` y esta) y petición de commit.

| Etapa | Contenido | Validación |
|---|---|---|
| **S1. Membrana axisimétrica hiperelástica** | `Source/Physics/Membrane.py`: elemento de línea en r–z, estiramientos meridiano y de aro, `λ₃` por incompresibilidad, energía neo-Hookeana y Mooney–Rivlin (tangente con JAX), carga de presión seguidora (su tangente no simétrica), control de volumen con la presión como multiplicador, extremos fijos o sobre el eje | **globo esférico** neo-Hookeano: `p R₀ / (μ H) = 2 (λ⁻¹ − λ⁻⁷)`, máximo en `λ = 7^(1/6) ≈ 1.383` con `p R₀ / (μ H) ≈ 1.24`, atravesado con control de volumen; **tubo en deformación plana** (`λ_z = 1`): `p R₀ / (μ H) = 1 − λ⁻⁴`; Mooney–Rivlin esférico frente a su fórmula cerrada; convergencia con h; volumen y masa del parison conservados a redondeo |
| **S2. Contacto con el molde (axisimétrico)** | molde como polilínea, detección por cruce, proyección y adherencia; avance hasta que el volumen llena la cavidad; relajación de campo de tensiones; salida del espesor sobre el molde | tubo que se infla dentro de un **molde cilíndrico**: espesor final `H R₀ / R_m` (masa conservada); tubo que llena un molde con **escalón o esquina**: adelgazamiento en la esquina frente al modelo geométrico de adherencia (conservación de volumen elemento a elemento; tomar el caso de referencia de la literatura de termoformado, p. ej. Rosenzweig, Narkis y Tadmor, *Polym. Eng. Sci.* 1979, comprobando la fuente); independencia del resultado del paso de volumen |
| **S3. Viscoelasticidad y temperatura** | ley de conformación en marco lagrangiano (`dc/dt = L c + c Lᵀ + f(c)`, la de `Viscoelastic.py` sin convección) en cada punto de Gauss, multimodo y con WLF; caudal de aire o presión de línea con ley de gas en lugar del volumen; columnas térmicas a través del espesor por nodo (las de `setThermal`): pared libre con convección al aire interior, pared en contacto con coeficiente de contacto al molde (`Mold.py` para el molde); cristalización de Nakamura en las columnas | **esfera de Maxwell convectivo superior** a presión constante frente a la EDO de la esfera integrada con `solve_ivp`; límite elástico (λ → ∞) frente a S1 neo-Hookeano; columna en contacto frente al enfriamiento 1D ya validado de `Test/test_mold.py`; balance de energía de pared y molde; tiempo de enfriamiento hasta la temperatura de desmoldeo |
| **S4. Parison desde el dado** | dado anular axisimétrico (dos superficies libres en `FreeSurface`), hinchamiento del diámetro y del espesor; descuelgue durante la extrusión con `MovingFreeSurface` y gravedad (o un modelo 1D de tubo delgado con viscosidad de Trouton); programación del espesor (apertura del dado función del tiempo); transferencia del parison (radio, espesor, temperatura y conformación residual a lo largo de z) como estado inicial de la membrana | hinchamiento anular newtoniano frente a valores publicados (buscar la fuente; no de memoria); dado anular de radio muy grande frente al hinchamiento plano ya validado (1.19); descuelgue newtoniano frente al modelo 1D de hilo viscoso integrado con `solve_ivp`; masa del parison conservada en la transferencia |
| **S5. Membrana 3D** | triángulos de 3 y 6 nodos sobre la superficie media (bases covariantes del elemento, sin usar el gradiente tangencial de la configuración actual), contacto con el molde de un STEP (punto más cercano de `PartWarpage`), cierre del molde y pellizco como restricción de los nodos que quedan entre las dos mitades; salida VTK con el espesor | S1 y S2 repetidos en 3D frente a su versión axisimétrica; tubo que llena un molde de sección cuadrada (simetría, adelgazamiento en las esquinas); bidón o botella real si hay datos medidos de espesor |
| **S6. Contracción y alabeo** | el espesor, la temperatura y la orientación (la conformación congelada) de S3/S5 como entrada de `Warpage`; elemento de cáscara o extrusión de la membrana a un sólido delgado (prisma/hex) para `Elasticity` | placa delgada frente al caso ya validado de `PartWarpage`; contracción libre de un tubo frente a la del PVT |

**Avance.** S1 y S2 hechas el 2026-11-23: `Source/Physics/Membrane.py` (`AxisymmetricMembrane`, `NeoHookean`, `MooneyRivlin`, `TensionField`,
`MoldProfile`, `inflate_into`, sección plana con `plane=True`), `Test/test_membrane.py` (10 pruebas) y `docs/fisicas/soplado.md`; resultados en
`docs/ESTADO.md`. La referencia de S2 no es de la literatura sino exacta: en deformación plana la parte libre es un arco de estiramiento uniforme,
y el modelo geométrico de adherencia del termoformado es la solución exacta (lámina soplada en una caja). **Pendiente de S2:** el tubo sujeto
por los dos extremos no se puede seguir con la ley hiperelástica: cuando el centro toca el molde, los cuellos junto a las mordazas pasan su
máximo de presión sin equilibrio cercano y saltan (riesgo 1). Se probó un camino viscoso en pseudotiempo, pero no llegaba a un equilibrio y se
retiró. Se resuelve en S3 con la ley viscosa, que da escala de tiempo al salto.

S3 hecha el 2026-11-23 (`ViscoelasticLaw`, `ViscoelasticMembrane.blow`, `GasSupply`, `WallThermal`; 15 pruebas en `Test/test_membrane.py`): el
tubo sujeto por los dos extremos ya se sopla entero. **Pendiente de S3:** la cristalización (Nakamura) y su calor latente en las columnas (hoy
solo una temperatura de no flujo), la conducción del molde (`Mold.py`; hoy el molde está a temperatura fija), el calentamiento viscoso, un
esquema de segundo orden en el tiempo y los datos de un HDPE real.

S4 hecha el 2026-11-23: `FreeSurface.AnnularFreeSurface` y `Pre_processing/AnnularDie.py` (hinchamiento en el dado anular), `Physics/Parison.py`
(extrusión con el hueco programado, descuelgue viscoelástico, paso a la membrana) y `Test/test_parison.py` (8 pruebas). **Pendiente de S4:** el
hinchamiento anular no tiene referencia publicada contrastada (solo el límite de la ranura plana y la independencia del dominio); el
hinchamiento se aplica de golpe a la salida y no se acopla al descuelgue (en particular, cambia con el hueco programado y aquí es constante);
el parison cuelga isotermo salvo `T_of_age`, sin columnas térmicas en el aire; el pellizco del fondo es un extremo sujeto.

S5, **en parte**, el 2026-11-24: `Source/Physics/Membrane3D.py` (`Membrane3D`, `MoldSurface`), `Source/Pre_processing/MembraneMesh.py` y
`Test/test_membrane3d.py` (6 pruebas). Validado: la esfera elástica frente a la exacta (órdenes 2 y 4), la viscoelástica frente a su EDO, el
tubo en un prisma cuadrado frente a la solución exacta de adherencia, la esfera en una esfera y la esfera en un cilindro frente al
axisimétrico. Cambios en el solver común para el 3D: componentes por nodo (`nd`), banda de contacto en `blow` (los nodos a menos de 1e-5 del
tamaño del molde se pegan al empezar el paso), se pega antes de guardar el estado del fundido, Newton acepta un residuo estancado por debajo
de 1000 veces la tolerancia (`stall_factor`) y la búsqueda del contacto para en un intervalo despreciable.

Segunda vuelta de S5, el 2026-11-25 (`Test/test_membrane3d.py`, 8 pruebas en 70 s):
- **Coste, 5 veces menos** (la esfera en el cilindro, de 109 a unos 20 s; el octante de 561 nodos, de 17 min a 2): casi todo el tiempo era la
  distancia al molde. `MoldSurface` parte los triángulos más largos que el 10 % de su tamaño (`max_edge`), busca vectorizada con una vía rápida
  exacta (los k centroides más cercanos bastan si el k-ésimo está más lejos que la cota más el radio máximo) y solo calcula la distancia exacta
  cerca de la pared (`exact_within`). Además, la matriz se ensambla una vez sobre los grados libres (tangente interna y hessiana del volumen
  juntas) y las tensiones de los triángulos de 6 nodos usan 3 puntos (el volumen, 7).
- **El polo, explicado:** la tapa del molde de la prueba tenía un agujero de 0.1 mm en el eje, y la distancia del polo saltaba al cruzarla.
  Con la tapa cerrada, el polo converge al axisimétrico (1.5 % y 0.3 % con 153 y 561 nodos; el ecuador, 0.13 % con 561).
- **El paso del parison a 3D** (`Parison.to_membrane3d`, `Membrane3D.set_conformation`) y la salida VTK (`Membrane3D.write_vtu`).

- **El tubo sujeto por los dos extremos, resuelto** (el mismo día). La causa no era la compresión sino el filtro de pasos de Newton: `_valid`
  rechazaba todo paso en que un triángulo hubiera girado más de 90° respecto a la referencia, y junto a las mordazas la pared gira de vertical
  a apoyada en la tapa sin invertirse. Newton acortaba el paso hasta pararse (37 de 43 pasos rechazados). Ahora `_valid` compara con la
  orientación al empezar el paso (que ningún elemento se pliegue dentro de un paso). El tubo se sopla entero sin `wrinkle`: en el 70 % central
  coincide con el axisimétrico (1.4 % con 20 × 4 elementos) y es simétrico alrededor (0.45 %); junto a las mordazas, donde la pared se tiende
  sobre las tapas comprimida alrededor, el 3D se aparta del axisimétrico (8–10 %), que no puede arrugarse. La esfera en el cilindro tampoco
  necesita ya `wrinkle` (da lo mismo). Las compresiones que se veían en los fallos eran del estado al que Newton no conseguía llegar.

- **El cierre del molde y el pellizco, hecho** (`prescribe` en el solver común: nodos con una trayectoria impuesta en el tiempo). El anillo de
  abajo se lleva a la costura en 50 ms, el cuarto de circunferencia tendido sobre y = 0 con su longitud, y luego se sopla. No hace falta el
  plano de simetría como pared: el tubo queda cerrado por la costura y la presión separa las dos capas por encima. **Aire de soporte:** una
  membrana no tiene rigidez a flexión y aplanar un cilindro no la estira, así que sin presión todo el tubo se aplana hasta arriba al cerrar;
  con 5 kPa el aplanamiento queda en los 20 mm de abajo, como en la máquina. Resultado: el fondo deja de ser axisimétrico (a 25 mm, la pared
  es un 8 % más gruesa a lo largo de la costura que a través) y el centro sigue siéndolo.

- **El parison soplado en 3D en la botella, con pellizco:** sección 9 del cuaderno `examples/Ejemplo_Extrusion_Soplado.ipynb`, con la
  animación `examples/soplado_botella_3d.gif` (el material, sin la malla: cada triángulo evaluado en una rejilla fina y un suavizado leve solo
  para la imagen). El diseño corregido de la sección 7 se pellizca con 1 kPa de soporte (con 5 kPa el parison, más fluido, se hincha antes de
  cerrar) y se sopla a 60 kPa: 422 de 423 nodos en el molde. La bolsa que queda es la de las orejas, los extremos de la costura donde la pared se
  dobla y el material se amontona: sus elementos se aplastan (el espesor se dispara) y la membrana no puede seguir.

**Pendiente de S5:**
- **La soldadura de la costura:** aquí es una línea; en la máquina, las cuchillas del molde aplastan una franja de unos milímetros.

S6, **en parte**, el 2026-11-25: `Source/Physics/WallWarpage.py` y `Test/test_wall_warpage.py` (3 pruebas). La pared axisimétrica al expulsarla
(su forma en el molde, el espesor de cada nodo y su perfil de temperatura) pasa a un sólido delgado de hex27 en un cuarto con simetría; cada
capa contrae de su temperatura a la ambiente y `Elasticity` da el alabeo y las tensiones residuales. Validado: la contracción uniforme sin
tensión (exacta) y el cilindro largo con gradiente a través de la pared frente a la flexión impedida en las dos direcciones (tensiones a 1 %,
radio medio a 0.8 %).

S6 completada el 2026-11-26 (`Test/test_wall_warpage.py`, 11 pruebas):
- **Cristalización de la pared:** `WallThermal(kinetics=..., latent=...)` lleva Nakamura en cada celda y suelta el calor latente; exacta frente a
  la ley isoterma y al balance de energía.
- **Contracción por volumen con la cristalinidad** (`TaitPVT.specific_volume_crystallinity`) y **por orientación** (la conformación congelada,
  una fracción `recovery` de su deformación elástica, anisótropa y sin cambio de volumen); exacta en una pared de orientación uniforme.
- **Tensiones dentro del molde:** `WallWarpage.history` sigue las instantáneas del enfriamiento (`record` en el soplado, `cool_in_air` después)
  con elasticidad incremental: cada capa nace sin tensión al solidificar, el molde sujeta la cara de los nodos pegados hasta la expulsión.
  Validada frente a la pared delgada por capas en 1D (2.3 %, el resto del orden de h/R) y frente a la solución libre cuando todo es sólido.
- **La pared de `Membrane3D`:** `WallWarpage3D`, cuñas de tri6 partidas en tres tet10 (sin tocar `Elasticity`); exacta en el octante de esfera
  y en una lámina orientada, y igual al axisimétrico en el cilindro.
- **PEAD de valores típicos:** `Source/data/materials/PEAD_soplado.json` (Tait, Nakamura–Hoffman–Lauritzen, calor latente), sin un grado
  medido detrás. Ejemplo en la sección 10 del cuaderno.

**Pendiente de S6:** el módulo del sólido con la temperatura y la cristalinidad, la fluencia después de expulsar, la recuperación de la
orientación como modelo (hoy un parámetro a ajustar) y los datos de un PEAD medido.

**Orden propuesto: S1 → S2 → S3 → S4 → S5 → S6.** S1 y S2 fijan la cinemática, la carga y el contacto con casos exactos antes de meter la reología,
que es donde los errores dejan de tener referencia. S4 puede adelantarse si interesa antes la etapa de extrusión que la de inflado: no depende de S1–S3.

## Riesgos

1. **Pérdida de rigidez:** pasado el máximo de presión, en compresión y en los nodos que acaban de entrar en contacto. El control de volumen y la
   relajación de campo de tensiones son las respuestas previstas; si el Newton no converge, un paso dinámico con inercia y amortiguamiento es el plan B.
2. **Adherencia y malla:** con adherencia, los nodos fijos no pueden redistribuir material, y el espesor en esquinas depende de la malla. Se mide con
   S2 (convergencia con h) antes de seguir.
3. **Datos del material:** el espesor depende mucho del espectro de relajación a la temperatura del parison. Sin un HDPE caracterizado (reometría
   oscilatoria y, si es posible, extensional), los resultados de S3 en adelante solo valen como tendencia.

## Preguntas abiertas

- ¿Qué polímero y qué grado? ¿Hay datos de reometría, PVT y cristalización, o hay que ajustarlos (`Fitting.py`)?
- ¿Hay una pieza de referencia con espesores medidos (corte de una botella o bidón) para validar S5?
- ¿Interesa el soplado con estirado (preformas de PET) más adelante? Cambia la ley del material (endurecimiento por deformación por debajo del
  fundido) y añade la varilla de estirado como un segundo contacto.
