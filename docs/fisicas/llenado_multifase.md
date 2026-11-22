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

## 4. Validación (`Test/test_mold_filling.py`, 5 pruebas)

Rendija 2 × 0.5, entrada parabólica de velocidad media `U = 1`, `μ = 2`, 10 elementos de alto.

| Caso | Resultado |
|---|---|
| Pendiente de `p` en la compuerta frente a la posición del frente, aire 1e-3 | +2.2 % de la lubricación `12 μ U/H²` |
| Ley de potencia `n = 0.5`, `dp/dx = 2 τ_w/H` | +0.85 % |
| Masa: integral de `φ` frente a lo que entra | 1e-4 de la cavidad |
| Condición cinemática del frente `(u − U e_x)·n` | media 0.09 U: frente estacionario de flujo de fuente |
| Aire con 1e-2 de la viscosidad | −6 %, peor que con 1e-3 |
| Simetría del frente | 6e-6; la punta va por delante de los lados |

## 5. Límites

Plano y Q1/P1 (axisimétrico y Taylor–Hood sin probar); sin temperatura (M5), línea de soldadura, 3D (M6), aire atrapado ni venteo parcial; la forma del frente no se ha comparado con una referencia de la literatura ni con `HeleShawFilling` (la pendiente de la lubricación es su límite newtoniano); el error de la pared es de primer orden; el sistema se reconstruye en cada paso (≈ 0.1 s por paso con 400 elementos). Si la razón de viscosidades resulta ser el límite, el siguiente paso es el dominio activo de [PLAN_MULTIFASE](../PLAN_MULTIFASE.md).
