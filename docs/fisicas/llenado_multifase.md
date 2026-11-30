# Llenado de molde fundido–aire (`MoldFilling`)

Fuente: `Source/Physics/MoldFilling.py` (con `LevelSet.py`). Etapa M4a de [PLAN_MULTIFASE](../PLAN_MULTIFASE.md). Es la versión de **mezcla**: el aire es un fluido de viscosidad diminuta que sale por los respiraderos, no un dominio que se desactive.

## 1. Qué resuelve

Un fundido que entra por una compuerta a caudal dado empuja el aire de una cavidad por contornos a `p = 0`. El flujo es de Stokes (Re ≪ 1 y tensión superficial despreciable frente a la viscosa), así que cada paso es:

1. Stokes de toda la malla con la viscosidad `μ(φ)`: media armónica `1/(φ/μ_fundido(γ̇) + (1−φ)/μ_aire)`, con `μ_aire = ratio · μ_fundido` (`MeltAirViscosity`; el fundido puede ser un número o una `ViscosityLaw`).
2. Transporte conservativo de `φ` con esa velocidad (`LevelSet.advance(..., conservative=True)`; la compuerta mantiene `φ = 1`) y reinicialización.

`Phase` es una física sin ecuación (`part_name = 'phase'`, campo `phi` fijado en todos los nodos) para que la ley de viscosidad de `ff` lea `φ` como lee cualquier campo: `Model(psc=[ff, Phase])`.

## 2. Uso

```python
model = Model(name='slit', dim=2, mesh=mesh, mat=material('X', miu=2.0), psc=[ff, Phase])
flow = model.physics.fluid
flow.addBC_VelocityEdges(inlet, perfil)                      # o el caudal por la compuerta
flow.addBC_OutletEdges(vent, 0.0, fully_developed=False)     # el aire sale aquí
flow.addBC_NoSlipEdges(walls)
flow.setViscosityLaw(MeltAirViscosity(2.0, ratio=1e-3), temperature='phi')
model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, ...)

ls = LevelSet(mesh); ls.set_signed_distance(lambda x, y: x0 - x)
filling = MoldFilling(model, ls, inlet, wall_edges=walls)
filling.run(until=lambda f: f.ls.volume() > 0.8 * V)
filling.history                                              # t, volumen, p en la compuerta, velocidad máxima, caudal
```

## 3. Decisiones y hallazgos

- **Heaviside afilado en la viscosidad** (`sharpness = 3`): con media armónica y razón 1e-3, las colas de `φ` (1e-2 a 1e-3 a unos pocos `ε` del frente) ya ablandan el fundido, y el frente efectivo queda lejos de `φ = 1/2`.
- **Forma conservativa del transporte** (`φ div u`): la velocidad de elementos Q1/P1 con PSPG no es solenoidal; la forma advectiva perdía un 3 % del volumen.
- **La pared** es el límite. Con `u = 0` el transporte no moja los nodos de la pared y la capa de aire pegada a ella lubrica el flujo (presión −15 %). Fijar `φ` de la pared tras cada paso crea fundido (+17 % de volumen); corregirlo con un desplazamiento global de la interfaz, o atar los nodos dentro del sistema, dio dedos de aire o ruido (±25 %). Se usa un `φ` de pared igual a la media de sus vecinos solo en la viscosidad (`LevelSet.wall_average`) y el conjunto de nivel queda intacto. Consecuencia: el fundido de los nodos de la pared no entra en la integral de `φ`, y el frente interior va más rápido, de primer orden (+8 % con 10 elementos de alto, +5 % con 20).
  **Medido (bloque 9):** el fundido que ve el flujo es más que el que entró en +3.2 % con 12 elementos de alto y +1.7 % con 24 (cociente 1.91: primer orden), la masa del conjunto de nivel sigue lo que entra a 4e-4, y el frente del flujo va a 1.074 U y 1.044 U. `filling.wall_excess()` da ese exceso sin conocer la respuesta, y el historial lleva `volume_seen`. **Cuarto intento, descartado:** transportar el frente con la velocidad tangencial de la primera capa interior en los nodos de la pared (para que el fundido la moje y la masa se cuente entera): con 10 elementos la pendiente de presión sube de +3.2 % a +5.5 % y el fundido que ve el flujo de 3.8 % a 6.0 %; con 20, de −2.0 % a −1.7 % y de 2.0 % a 2.6 %. Y sin el promedio de pared (el flujo ve el conjunto de nivel tal cual) la capa de aire de la pared lubrica y la pendiente cae −37 % (10) y −26 % (20).

## 4. Validación (`Test/test_mold_filling.py`, 5 pruebas)

Rendija 2 × 0.5, entrada parabólica de velocidad media `U = 1`, `μ = 2`, 10 elementos de alto.

| Caso | Resultado |
|---|---|
| Pendiente de `p` en la compuerta frente a la posición del frente, aire 1e-3 | +3.2 % de la lubricación `12 μ U/H²` con 10 elementos (coincidencia de un ajuste global: **por tramos va de −27 % a +19 %**); estable desde 12 elementos: −3.2 % (12) y −0.2 % (24), por tramos dentro de ±5 % |
| Ley de potencia `n = 0.5`, `dp/dx = 2 τ_w/H` | +0.85 % |
| Masa: integral de `φ` frente a lo que entra | 1e-4 de la cavidad |
| Condición cinemática del frente `(u − U e_x)·n` | media 0.09 U: frente estacionario de flujo de fuente |
| Aire con 1e-2 de la viscosidad | −6 %, peor que con 1e-3 |
| Simetría del frente | 6e-6; la punta va por delante de los lados |

## 5. Temperatura (M5)

Con la física de calor en el modelo, `MoldFilling` resuelve en cada paso `u`, `p` y `T` a la vez (Euler implícito; el flujo no tiene inercia y sus filas son algebraicas) con el frente fijo, y después mueve el frente. Se configura así:

```python
model = Model(..., psc=[ff, ht, Phase])
model.physics.setVelocity('u'); model.physics.setStabilization('SUPG')
flow.setViscosityLaw(MeltAirViscosity(CrossWLF(...), reference=mu0_a_T_melt), fields=('T', 'phi'))
flow.setViscousHeating(True)
heat.setConductivityLaw(lambda T, phi: k_aire + (k - k_aire) * heaviside_afilado(phi), depends_on=('T', 'phi'))
heat.addBC_TemperatureEdges(compuerta, T_fundido); heat.addBC_TemperatureEdges(paredes, T_molde)
filling = MoldFilling(model, ls, compuerta, wall_edges=paredes, speed=1.5 * U)    # speed fija el primer paso
```

`rho Cp` es el del fundido en todo el dominio (el aire no enfría el frente, solo `k(phi)` impide que lo conduzca). La capa congelada sale sola de la ley Cross–WLF (a 50 °C, 1e9 Pa s).

Validación (`Test/test_mold_filling_thermal.py`, rendija de 2 mm, ley Cross–WLF de un ABS ilustrativo, `U = 25 mm/s`):

| Caso | Resultado |
|---|---|
| Isotermo: gradiente de presión del fundido frente a la integración exacta de la ley | +0.74 % |
| Fundido adiabático: `T` en el fundido, también en el frente | 230 ± 1e-5 K |
| Energía almacenada frente a la disipación viscosa integrada | −2.75 % |
| Paredes a 50 °C y calentamiento: gradiente a 5–8 mm frente a `HeleShawFilling` térmico | +3.7 % (12 elem.), +1.1 % (16); +7 % a 2–5 mm de la entrada |

La presión en la compuerta frente a la posición media del frente da −6 % con una ley muy adelgazante aunque el gradiente local sea exacto: es el error de la pared de la sección 3, así que las pruebas comparan gradientes locales.

## 6. 3D (M6, parcial)

Funciona con hexaedros (hex8) sin cambiar la interfaz: las caras de contorno (`mesh.boundary_faces`) entran como las aristas en 2D. Dos precauciones:

- `flow.viscous_projection = False`: el esfuerzo recuperado por parches de PSPG rompía la invariancia en z de una losa (u_x variaba un 6 % entre planos de simetría) y costaba 5 veces más tiempo por paso. Sin él la pendiente de la presión es menos precisa.
- La reinicialización del conjunto de nivel necesita en 3D el recorte de `phi` a [0, 1] en su flujo de compresión (hecho siempre) y la difusión tangencial del esquema original (`LevelSet(tangential_diffusion=1)` por omisión en 3D). Sin ellos el sobreimpulso del transporte (`phi` = 1.04, donde `φ(1−φ) < 0`) amplificaba el ruido de redondeo de los modos transversales (1e-15 a 1e-2 en diez pasos) y costaba un 5 % de la pendiente de presión.

Validación (`Test/test_mold_filling_3d.py`): losa 2 × 0.5 × 0.1 con simetría en z, gradiente a −0.28 % de la lubricación con 8 elementos de alto e invariante en z a 1e-14; conducto rectangular 0.5 × 0.3 con el perfil exacto de la serie, gradiente a −2.2 % del que corresponde al caudal que entra. Coste: 0.18 s por paso con 512 elementos, 0.31 con 960. El térmico 3D solo se probó a mano (`Test/manual/mold_filling_3d_thermal.py`, 16 minutos): gradiente a 5–8 mm −4.4 % del 2D extruido, pero la temperatura máxima sale 258 °C frente a 240.7 °C en 2D: es calentamiento viscoso en la zona de mezcla del frente (273 a 279 °C con 8 elementos en 2D), un artefacto de la mezcla. Con 8 elementos en el espesor el térmico 3D diverge: tratarlo como no fiable.

**Axisimétrico** (`Model(..., axisymmetric=True)` y `LevelSet(mesh, axisymmetric=True)`; `x = r`, `y = z`): tubo de radio 0.25 llenado por el eje, gradiente de presión a −0.24 % de Hagen–Poiseuille, caudal a −0.5 %, masa a 8e-5 (`test_axisymmetric_tube`).

## 7. Obstáculos y línea de soldadura

Con una malla de gmsh (triángulos) con grupos nombrados, el agujero entra como una pared más: `walls = boundary_edges('walls') + boundary_edges('hole')`. El fundido se divide, las ramas se
encuentran detrás del obstáculo y el aire de la estela queda atrapado (es incompresible y no tiene respiradero). `Test/test_mold_filling_weld.py`: placa 2 × 1 con un agujero de radio 0.2; el
caudal se reparte 0.495 / 0.495 de Q, el frente es simétrico (media 0.013 de `phi`) y la masa se conserva a 5e-4. No hay referencia externa de la posición de la soldadura.

## 8. Límites

**Resolución mínima.** Con 8 a 10 elementos en el espesor, la presión de la compuerta frente a la posición del frente no es una recta (el flujo de fuente del frente no se ha establecido: la pendiente de tres tramos de 0.5 cambia en más de 0.4 de la lubricación; con 12 elementos, en menos de 0.08). `Test/test_mold_filling_limits.py` (2 pruebas).

**Frente a Hele-Shaw y a Cadmould.** El multifase resuelve la sección completa (Stokes en el plano de la sección), `HeleShawFilling` promedia el espesor. Para una rendija newtoniana ambos tienen la lubricación como límite, y la comparación con temperatura (gradiente a 5–8 mm frente a `HeleShawFilling` térmico: +3.7 % con 12 elementos, +1.1 % con 16) ya estaba. La carcasa de Cadmould (22 cm³, paredes de 1 mm, 11 183 nodos en doble superficie) sí se compara con Hele-Shaw (`docs/PLAN_INYECCION.md`: tiempo por volumen a 0.6 %, presión de entrada 0.79 a 0.88 de la de Cadmould), **pero no con el multifase**: exigiría una malla 3D con al menos 12 elementos en el espesor de 1 mm sobre una pieza de más de 100 mm (millones de elementos), con el 3D que hoy solo está probado en hexaedros y con un térmico 3D que diverge con 8 elementos en el espesor.

Q1/P1 (Taylor–Hood sin probar; plano, axisimétrico y 3D con hexaedros probados); sin línea de soldadura, 3D (M6), aire atrapado ni venteo parcial; la forma del frente no se ha comparado con una referencia de la literatura ni con `HeleShawFilling` (la pendiente de la lubricación es su límite newtoniano); el error de la pared es de primer orden (atar los nodos de la pared dentro del sistema se reintentó y deja una capa estancada); el sistema se reconstruye en cada paso (≈ 0.1 s por paso con 400 elementos, 0.5 s con 1 400 en el caso térmico). Si la razón de viscosidades resulta ser el límite, el siguiente paso es el dominio activo de [PLAN_MULTIFASE](../PLAN_MULTIFASE.md).
