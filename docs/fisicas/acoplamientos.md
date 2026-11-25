# Acoplamiento de físicas (`CoupledPhysics`)

Fuente: `Source/Physics/Coupled.py`. Lo usa `Model` cuando `psc` es una lista o tupla (`Source/core.py`).

## 1. Qué resuelve

Un modelo puede resolver varias físicas a la vez sobre la misma malla: por ejemplo calor y especies (reactor exotérmico), flujo y calor (llenado no isotermo), o flujo y viscoelasticidad. `CoupledPhysics` no añade ninguna ecuación propia. Reúne las partes en un solo sistema:

- Todos los campos de las partes viven en un mismo `DofLayout`, y sus términos se ensamblan en un único `System`, con un único Newton.
- Como cualquier término puede leer campos de otras partes, el acoplamiento aparece de forma natural. Una reacción usa la temperatura `T` en la ley de Arrhenius, y el calor de reacción es una fuente de la ecuación de `T`. Un flujo calcula `u` y el calor y las especies lo transportan con esa misma `u`.

Las ecuaciones de cada parte están en su documento: [transferencia de calor](transferencia_calor.md), [flujo de fluidos](flujo_fluidos.md), [transferencia de masa](transferencia_masa.md), [viscoelasticidad](viscoelasticidad.md), [turbulencia](turbulencia.md), [Darcy](flujo_darcy.md) y [llenado Hele-Shaw](llenado_hele_shaw.md).

No hay condiciones de interfaz separadas. El acoplamiento es el hecho de que las partes comparten campos y términos: no existe un flujo de calor o de masa entre partes que haya que imponer aparte.

## 2. Cómo se configura

```python
model = Model(name='reactor', dim=1, mesh=mesh, mat=material(...), psc=[ht, mt])

model.physics.addBC_Temperature(0, 25.0)            # delegado a la parte de calor
model.physics.addBC_Concentration(0, 'A', 1.0)      # delegado a la parte de masa
model.physics.heat.Convection = True                # los atributos se fijan en la parte
```

- **Lista de clases, no instancias.** `psc` recibe las clases (`ht`, `mt`, `ff`, ...). `CoupledPhysics` instancia cada una con el modelo.
- **Nombre de cada parte.** La clave de `model.physics.<nombre>` es el atributo `part_name` de la clase, o su nombre si no lo tiene. Los nombres que usa el código son:

  | Clase | `part_name` |
  |---|---|
  | `ht` | `heat` |
  | `mt` | `mass` |
  | `ff` | `fluid` |
  | `darcy` | `flow` |
  | `ve` | `viscoelastic` |
  | `sa`, `sst` | `turbulence` |

- **Dos partes de la misma clase.** Una segunda instancia de la misma clase con el mismo nombre se rechaza con `ValueError` ("aparece dos veces"). Si de verdad hacen falta dos, hay que darle a una un `part_name` distinto.
- **Campos repetidos.** Dos partes que definen la misma variable (por ejemplo, dos físicas con `T`) producen un `ValueError` al leer `var`. Eso ocurre cuando el modelo construye sus campos.
- **Delegación.** Los métodos y atributos que no define el conjunto se buscan en las partes, en el orden de la lista `psc`. Si más de una parte tiene el mismo nombre, gana la primera.
- **Asignación.** Asignar un atributo que pertenece a una parte, directamente sobre el conjunto (`model.physics.Convection = True`), lanza `AttributeError` y pide que se escriba en la parte (`model.physics.heat.Convection`). Así el valor nunca se pierde.
- **Velocidad compartida.** `model.physics.setVelocity('u')` asigna la velocidad a todas las partes que transportan, con la excepción de las partes que calculan la velocidad (`computes_velocity`, la parte de flujo). Así el calor y las especies se convectan con el campo calculado.
- **Estabilización.** `model.physics.setStabilization('SUPG')` se aplica a las partes que transportan. La parte de flujo conserva su propia estabilización (PSPG), que se fija en la propia parte.
- **Descripción.** `model.physics_status` muestra las descripciones de las partes, leídas en el momento.

### Patrones de acoplamiento usados en los ejemplos

| Combinación | Acoplamiento | Ejemplo |
|---|---|---|
| `[ht, mt]` | Reacción Arrhenius: `T` alimenta la tasa, la reacción libera calor | `Example_Reactive_Heat.py`, `Test/test_coupling.py` |
| `[ff, ht]` | Calor convectado por `u`, disipación viscosa, flotación de Boussinesq | `Example_Polymer_Slit_Die.py`, `Example_Natural_Convection.py` |
| `[ff, ht, mt]` | Flotación solutal con la concentración y calor en la misma malla | `Test/test_buoyancy.py` |
| `[ff, ve]` | Viscoelasticidad sobre el flujo | `Example_Viscoelastic_Contraction.py` |
| `[ff, ve, ht]` | Viscoelasticidad no isoterma | `Example_Viscoelastic_NonIsothermal.py` |
| `[ff, sa]`, `[ff, sst]` | RANS con viscosidad efectiva | `Example_Turbulent_Channel.py` |
| `[darcy, mt]` | Transporte de especies por la velocidad de Darcy | `Example_Darcy_Transport.py` |

## 3. Condiciones de contorno

Las condiciones de contorno son las de cada parte, y se aplican igual que si la física estuviera sola. Por ejemplo, con `[ht, mt]`:

- Temperatura fija: $T = T_0$ en el nodo o borde (`addBC_Temperature`).
- Concentración fija: $c_i = c_{i,0}$ (`addBC_Concentration`).
- Flujo de calor o de especie, convección y radiación: las de la parte de calor o de masa, con sus ecuaciones.

El acoplamiento no añade condiciones en la frontera. Las ecuaciones que lo definen son las de los términos de fuente y de convección, descritas en la sección 1 y en los documentos de cada física.

## 4. Salidas

- Los campos se leen por nombre desde el modelo: `model.sol['T']`, `model.sol['A']`, `model.sol['u']`. Cada campo es el de su parte, sin prefijo.
- `model.physics.parts` es el diccionario `nombre -> parte`, para acceder a una parte concreta (`model.physics.parts['heat']`).
- Las salidas propias de cada física (por ejemplo, flujos en el contorno) se piden sobre la parte que las define, como `model.physics.heat.<método>`. Consultar el documento de la física para su firma exacta.

## 5. Ejemplos

Reactor exotérmico con calor y especies (1D, la reacción A → C con ley de Arrhenius):

```python
from Source.core import Model
from Source.Material import material
from Source.Physics.HeatTransfer import ht
from Source.Physics.MassTransfer import mt
from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers

model = Model(name='reactor', dim=1, mesh=mesh,
              mat=material('X', k=2.0, rho=5.0, Cp=1.0), psc=[ht, mt])

for s in ('A', 'C'):
    model.physics.mass.setChemSpecies(s, s)
    model.physics.mass.setDiffusivity(s, 1.0)

model.physics.mass.addReaction({'A': -1, 'C': 1}, k0=3.0e4, E_R=2000.0,
                               T='T', order={'A': 1}, dH=-40.0)

model.physics.initField('T', 25.0)
model.physics.initField('A', 0.5)
model.physics.initField('C', 0.2)
model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear,
                          Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
model.solve()
```

Un flujo con calor (`Example_Polymer_Slit_Die.py`, resumido):

```python
model = Model(name='rendija', dim=2, mesh=mesh,
              mat=material('PP', miu=mu0, rho=RHO, Cp=CP, k=K), psc=[ff, ht])
model.physics.setVelocity('u')           # el calor viaja con la velocidad calculada
model.physics.fluid.setViscousHeating(True)
```

La estabilización SUPG del calor se activa con `model.physics.setStabilization('SUPG')`, como en `Example_Natural_Convection.py`.

Ver también `Test/test_coupling.py`, que compara el reactor adiabático con la solución de una EDO independiente y verifica la conservación de $\rho C_p T + Q A$ y de $A + C$.

## 6. Validación

Tests que cubren el acoplamiento:

- `Test/test_coupling.py`: reactor adiabático contra EDO (`test_adiabatic_reactor_follows_the_ode`), orden temporal de Euler y Crank-Nicolson, conservación exacta de las invariantes, equivalencia 1D/2D en estado estacionario, Jacobiano con bloques cruzados calor-especie comparado con diferencias finitas, y las reglas de composición (`test_composition_delegation_and_errors`, `test_composition_rejects_repeated_physics_and_fields`, `test_reaction_errors`).
- `Test/test_buoyancy.py`: flotación con `[ff, ht]` y `[ff, ht, mt]`.
- `Test/test_axisymmetric.py`: `[ff, ht]` axisimétrico.
- `Test/test_convection_supg.py`: `test_shared_velocity_makes_heat_and_species_follow_the_same_flow`, con `[ht, mt]` y `setVelocity`.

Comando (desde la raíz del proyecto):

```bash
.venv/Scripts/python.exe -m pytest Test/test_coupling.py -v
```

No se han ejecutado en esta documentación; las afirmaciones se han contrastado leyendo el código y los tests.

## 7. Limitaciones

- **Sin acoplamiento automático entre físicas.** Las partes se acoplan porque comparten nombres de campo. Si dos partes usan el mismo campo con significados distintos, el modelo no lo detecta.
- **Orden de resolución de atributos.** Si dos partes tienen un atributo con el mismo nombre, la búsqueda del conjunto devuelve la primera de `psc`. Para evitar sorpresas, fijar siempre el atributo en la parte concreta.
- **`setVelocity` y `setStabilization` no pasan por la parte de flujo.** La parte de flujo calcula su propia velocidad y su propia estabilización. Por eso `model.physics.setVelocity('u')` no tiene efecto sobre ella.
- **Partes de la misma clase.** Hay que darles `part_name` distintos.
- **La detección de campos repetidos es diferida.** El `ValueError` aparece al leer `var`, no al construir el `Model`.
- **Sin acoplamiento de superficie libre.** `FreeSurface` no es una parte: se documentará aparte.
