# Flujo de fluidos incompresible (`ff`)

**Archivo fuente:** `Source/Physics/FluidFlow.py`
**Campos:** `u` (velocidad vectorial, m/s) y `p` (presión, Pa)
**Nombre en acoplamientos (`CoupledPhysics`):** `fluid`
**Clase:** `ff(physics)`, subclase de `physics` (`Source/Physics/Physics.py`)

---

## 1. Qué resuelve a nivel físico

Esta física resuelve el flujo de un fluido **incompresible** y viscoso: conservación de la cantidad de movimiento y de la
masa.

$$
\rho\left(\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\mathbf{u}\right) = \nabla\cdot\boldsymbol{\sigma} + \mathbf{f}
\qquad
\nabla\cdot\mathbf{u} = 0
$$

con el tensor de tensiones de Newton

$$
\boldsymbol{\sigma} = -p\,\mathbf{I} + 2\mu\,\boldsymbol{\varepsilon}(\mathbf{u}),
\qquad
\boldsymbol{\varepsilon}(\mathbf{u}) = \tfrac12\left(\nabla\mathbf{u} + \nabla\mathbf{u}^T\right)
$$

| Símbolo | Significado | Unidades típicas |
|---|---|---|
| $\mathbf{u}$ | Velocidad (incógnita) | m/s |
| $p$ | Presión (incógnita) | Pa |
| $\rho$ | Densidad | kg/m³ |
| $\mu$ | Viscosidad dinámica (constante, o función de $\dot\gamma$ y $T$) | Pa·s |
| $\mathbf{f}$ | Fuerza por unidad de volumen (gravedad, flotación, otra) | N/m³ |
| $\dot\gamma$ | Velocidad de deformación, $\dot\gamma = \sqrt{2\,\boldsymbol\varepsilon:\boldsymbol\varepsilon}$ | 1/s |

Según la configuración, la física toma una de estas formas:

- **Flujo reptante (Stokes), por defecto:** se omite la inercia $(\mathbf{u}\cdot\nabla)\mathbf{u}$ y $\rho\,\partial_t\mathbf{u}$.
  Es el régimen de número de Reynolds muy bajo, típico de extrusión de polímeros.
- **Navier-Stokes**, con `setInertia(True)`: incluye $\rho(\mathbf{u}\cdot\nabla)\mathbf{u}$ y resuelve un problema no lineal.
- **Fluido generalizado (no newtoniano)**, con `setViscosityLaw`: $\mu = \mu(\dot\gamma, T)$ según `Source/Physics/Rheology.py`.
- **Flotación de Boussinesq**, con `setBoussinesq`: $\mathbf{f}_b = -\rho_0\,\beta\,(\phi - \phi_\text{ref})\,\mathbf{g}$.
- **Disipación viscosa**, con `setViscousHeating`: fuente de calor $\Phi = \mu\,\dot\gamma^2$ en la ecuación de la energía
  (`Source/Physics/HeatTransfer.py`).
- **Compresible**, con `setDensityLaw`: densidad $\rho(p, T)$ (p. ej. Tait), ver sección 2.6.

### 1.1 Formulación numérica (resumen)

Los elementos de igual orden (Q1/P1, Q4/P1) no cumplen la condición inf-sup. La física añade un término de
**estabilización PSPG** (Pressure-Stabilizing Petrov-Galerkin) a la ecuación de continuidad, con el residuo de momento
$R_M$:

$$
R_p = \int q\,\nabla\cdot\mathbf{u} + \int \tau\,\nabla q\cdot R_M,
\qquad
R_M = \rho\left(\partial_t\mathbf{u} + (\mathbf{u}\cdot\nabla)\mathbf{u}\right) + \nabla p - \mathbf{f} - \nabla\cdot\tilde{\boldsymbol\sigma}
$$

con $\tau = 1/\sqrt{(2\rho|\mathbf{u}|/h)^2 + (12\mu/h^2)^2}$ (para flujo reptante, $\tau = h^2/(12\mu)$). Con inercia,
el término se completa con SUPG y LSIC (grad-div).

Si la malla es **cuadrática** (Q9 o T6), la física usa **Taylor-Hood** (Q2/Q1, P2/P1): estable por sí misma, sin PSPG.
La presión se define en los vértices. La malla decide el elemento: no se elige a mano.

---

## 2. Cómo se configura

### 2.1 Creación del modelo

```python
from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.enums import ElementType

mesh = Mesh()
mesh.generate2DMesh((1.0, 1.0), (40, 40), ElementType.quadrilateral)

model = Model(name='cavidad', dim=2, mesh=mesh,
              mat=material('fluido', miu=1.0, rho=1.0),
              psc=ff)
fluid = model.physics.fluid     # o model.physics si solo hay una física
```

Parámetros de `material` usados por `ff`:

| Parámetro | Uso | Por defecto |
|---|---|---|
| `miu` | Viscosidad dinámica $\mu$ | 1.0 |
| `rho` | Densidad $\rho$ (inercia, término transitorio, gravedad) | 0.0 |

### 2.2 Viscosidad

```python
fluid.setViscosity(0.5)                       # constante, o función de (x, y)
fluid.setViscosityLaw(law)                    # μ(γ̇, T): law de Source.Physics.Rheology
```

- `setViscosity` elimina cualquier ley de viscosidad.
- `setViscosityLaw` convierte el problema en **no lineal** (`ProblemType.nonlinear`). Si la ley lee la temperatura,
  toma el campo `T` del mismo modelo (`Model(psc=[ff, ht])`); el parámetro `temperature` permite otro campo (p. ej.
  `'nut'` para una viscosidad turbulenta). Las leyes de varios campos se indican con `fields=(...)`.
- Leyes disponibles (`Rheology.py`): `Newtonian`, `PowerLaw`, `CarreauYasuda`, `Cross`, `CrossWLF`, `Bingham`,
  `HerschelBulkley`, `Arrhenius`, `Exponential`.
- Para leyes que adelgazan con el corte, conviene arrancar desde una solución newtoniana: resolver con `setViscosity`
  primero, luego activar la ley y volver a resolver.

### 2.3 Inercia (Navier-Stokes)

```python
fluid.setInertia(True)                        # Navier-Stokes, Newton por defecto
fluid.setInertia(True, linearization='picard')
```

- Requiere $\rho > 0$. Para Reynolds altos, resolver una secuencia de velocidades crecientes, cada una arrancando de la
  anterior.

### 2.4 Estabilización

```python
fluid.setStabilization('PSPG')   # por defecto con malla lineal
fluid.setStabilization('SUPG')   # solo con Taylor-Hood (malla cuadrática), flujos dominados por convección
fluid.setStabilization(None)
```

- Con malla lineal, `'PSPG'` es obligatorio (si no, el sistema no es estable).
- Con malla cuadrática, `'PSPG'` da error: Taylor-Hood no lo necesita.
- `setGradDiv(gamma)` añade $\int \gamma\,(\nabla\cdot\mathbf{u})(\nabla\cdot\mathbf{v})$. Es consistente (se anula en la solución exacta)
  y acerca la divergencia discreta a cero. Un $\gamma$ grande bloquea la velocidad: empezar cerca de $\rho U L$ o de $\mu$.

### 2.5 Fuerzas de volumen y flotación

```python
fluid.setGravity((0.0, -9.81))         # ρ g, con la densidad del material
fluid.setBodyForce(lambda x, y: (0.0, -f0 * y))   # f(x, y), N/m³
fluid.setBoussinesq((0.0, -9.81), beta=2e-4, reference=20.0, field='T')
fluid.setViscousHeating(True, field='T')
```

- `setBoussinesq` añade $-\rho_0\beta(T - T_\text{ref})\,\mathbf{g}$. La presión que se devuelve es la desviación de la
  hidrostática. Se puede llamar una vez por campo (térmico y de concentración se suman). Con `beta=0` se elimina.
  Requiere `ProblemType.nonlinear`.

### 2.6 Flujo compresible

```python
from Source.Physics.Rheology import TaitPVT
fluid.setDensityLaw(TaitPVT(...), temperature='T', ambient=1.0e5, compression_heating=True)
```

- Necesita Taylor-Hood (malla cuadrática) y no es válido en axisimétrico.
- La continuidad se escribe en forma conservativa: $\frac{1}{\rho_\text{ref}}\left[\partial_t\rho + \nabla\cdot(\rho\mathbf{u})\right] = 0$,
  con $\rho(p, T)$ y $p$ absoluta ($p$ del modelo + `ambient`).
- Permite calcular empaquetamiento (la presión de compactación aparece por la derivada temporal de $\rho$).
- `compression_heating=True` añade la fuente $\beta\,T\,Dp/Dt$ a la energía.
- `setDensityLaw(None)` vuelve al flujo incompresible.

### 2.7 Presión de referencia

```python
fluid.setPressureReference(point=(0.0, 0.0), value=0.0)   # o node=id
```

Solo es necesario si **todas** las fronteras tienen condiciones de velocidad (entonces la presión tiene un nivel indeterminado).
Si no se llama, se usa automáticamente el primer nodo con valor 0 y se registra un aviso.

### 2.8 Configuración del solver

```python
from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers

model.solverConfiguration(Study=StudyType.steady_state,
                          Type=ProblemType.linear,        # nonlinear con inercia, viscosidad no newtoniana, flotación...
                          Method=SolverType.direct,
                          Solver=DirectSolvers.PARDISO)
model.solve()
```

Sin inercia, sin ley de viscosidad y sin flotación, el problema es lineal. En cualquier otro caso usar `nonlinear`.

---

## 3. Condiciones de contorno

Se aplican sobre aristas (2D) con los métodos `addBC_*Edges`. El campo es el vector $\mathbf{u}$; la presión solo entra
en la condición de salida.

### 3.1 Velocidad impuesta (Dirichlet)

| Método | Descripción |
|---|---|
| `addBC_VelocityEdges(edges, u)` | Fija $\mathbf{u}$ en los nodos de las aristas. `u` es una secuencia con una entrada por componente; `None` deja libre esa componente. Puede ser una función $\mathbf{u}(x, y)$. |
| `addBC_Velocity(id, u)` | Igual, en un nodo (por id). |

Ecuación:

$$
u_i = g_i(\mathbf{x}) \quad \text{en } \Gamma_D \quad (\text{para cada componente } i \text{ no libre})
$$

Las componentes libres no imponen nada. Ejemplo: una entrada con perfil $u_x = U(y)$ y $u_y$ libre:
`addBC_VelocityEdges(inlet, (lambda x, y: U(y), None))`.

### 3.2 Pared sin deslizamiento

| Método | Ecuación |
|---|---|
| `addBC_NoSlipEdges(edges)` | $\mathbf{u} = \mathbf{0}$ en $\Gamma_W$ |

### 3.3 Plano de simetría o pared deslizante (cualquier dirección)

| Método | Ecuación |
|---|---|
| `addBC_SymmetryEdges(edges)` (alias `addBC_SlipEdges`) | $\mathbf{u}\cdot\mathbf{n} = 0$ y $\boldsymbol\sigma\cdot\mathbf{n}\cdot\mathbf{t} = 0$ en $\Gamma_S$ |

La primera es Dirichlet sobre la componente normal; la segunda es la condición natural (sin tracción tangencial).
Con aristas alineadas con un eje (todas horizontales o todas verticales) se fija esa componente. Con paredes en cualquier dirección
la condición $\mathbf{u}\cdot\mathbf{n} = 0$ se impone atando las componentes de la velocidad en cada nodo (la normal es el promedio
de las caras vecinas, exacta en una pared recta): la componente de mayor peso sigue a las otras (`System.tie_dofs`) y las funciones
de prueba siguen la restricción. Un nodo con tantas direcciones independientes como dimensiones (esquina de dos paredes) queda con
velocidad nula; en una arista 3D entre una pared oblicua y un plano alineado queda libre solo la componente a lo largo de la arista.
No admite velocidad impuesta distinta de cero en esos nodos (error). Una pared curva usa la normal promediada: la restricción es
aproximada y converge con la malla.

### 3.4 Pared con deslizamiento según una ley de fricción

| Método | Descripción |
|---|---|
| `addBC_SlipLawEdges(edges, law)` | Sin flujo normal, y tracción tangencial dada por la ley de deslizamiento de `Rheology` |

Ecuaciones:

$$
\mathbf{u}\cdot\mathbf{n} = 0,
\qquad
\boldsymbol\sigma\cdot\mathbf{n}\cdot\mathbf{t} = \tau_w(u_s), \quad u_s = \mathbf{u}\cdot\mathbf{t}
$$

Leyes disponibles:

- `NavierSlip(beta)`: $\tau_w = \beta\,u_s$ (lineal). Longitud de extrapolación $\mu/\beta$.
- `PowerSlip(k, m, tau_c, u_c, u_min)`: $\tau_w = k\,|u_s|^{m-1}u_s$ (ley de potencia de los polímeros fundidos), con
  un escalón opcional $\tau_c$ por debajo del cual la pared se "pega".

La ley es no lineal en los casos generales: use siempre `ProblemType.nonlinear`.

### 3.5 Salida (presión impuesta)

| Método | Descripción |
|---|---|
| `addBC_OutletEdges(edges, p=0.0, fully_developed=True)` | Tracción normal $-p\,\mathbf{n}$ |

Ecuación:

$$
\boldsymbol\sigma\cdot\mathbf{n} = -p\,\mathbf{n} \quad \text{en } \Gamma_\text{out}
$$

`p` puede ser número o función de las coordenadas. Con `fully_developed=True` se fija además la componente tangencial de
la velocidad a cero (en una arista oblicua, 2D, la componente a lo largo de la arista), lo que hace compatible la forma de tensión con un perfil
completamente desarrollado (Poiseuille). Con `False` solo se impone la tracción normal.

### 3.6 Tracción general

| Método | Descripción |
|---|---|
| `addBC_TractionEdges(edges, t)` | $\boldsymbol\sigma\cdot\mathbf{n} = \mathbf{t}$ en $\Gamma_T$ |

`t` es un vector o una función $\mathbf{t}(x, y)$, en N/m². Es la fuerza por unidad de área que actúa sobre el fluido.

### 3.7 Fronteras sin condición

Una frontera sin condición de velocidad es **libre de tracción** por la forma débil: $\boldsymbol\sigma\cdot\mathbf{n} = \mathbf{0}$.

---

## 4. Salidas útiles

| Método | Qué devuelve | Ecuación |
|---|---|---|
| `fluid.flowRate(edges, u=None)` | Caudal que sale por las aristas | $Q = \int_\Gamma \mathbf{u}\cdot\mathbf{n}\,d\Gamma$ [m²/s por unidad de profundidad]; en axisimétrico $2\pi\int u\cdot n\,r\,ds$ [m³/s] |
| `fluid.boundaryForce(edges, rate=None)` | Fuerza del fluido sobre una frontera (arrastre y sustentación) | $\mathbf{F} = \int_\Gamma \boldsymbol\sigma\cdot\mathbf{n}\,d\Gamma$ [N por unidad de profundidad] |
| `fluid.derived_fields` (nodal, tras resolver) | `shear_rate` ($\dot\gamma$) y, con ley de viscosidad, `viscosity` ($\mu$) | — |

`boundaryForce` se calcula con los residuos nodales (sin condiciones de contorno), que es la integral consistente de
$\boldsymbol\sigma\cdot\mathbf{n}$, más precisa que integrar la tensión de la solución discreta.

---

## 5. Ejemplos de uso

### 5.1 Cavidad con tapa móvil, Navier-Stokes (`Example_NavierStokes_Cavity.py`)

```python
model = Model(name='cavidad', dim=2, mesh=mesh,
              mat=material('fluido', miu=1.0 / REYNOLDS, rho=1.0), psc=ff)
model.physics.setInertia(True)
model.physics.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: y > 1 - 1e-9), (1.0, 0.0))
model.physics.addBC_NoSlipEdges(mesh.boundary_edges(lambda x, y: y < 1e-9 or x < 1e-9 or x > 1 - 1e-9))
model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear,
                          Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
```

### 5.2 Rendija de extrusión de polímero, no isotérmica (`Example_Polymer_Slit_Die.py`)

```python
model = Model(name='rendija', dim=2, mesh=mesh,
              mat=material('PP', miu=mu0, rho=RHO, Cp=CP, k=K), psc=[ff, ht])
fluid = model.physics.fluid
fluid.setViscosityLaw(law)                       # p. ej. Cross-WLF
fluid.setViscousHeating(True)
fluid.addBC_VelocityEdges(inlet, inlet_profile(q))
fluid.addBC_SymmetryEdges(axis)
fluid.addBC_NoSlipEdges(wall)
fluid.addBC_OutletEdges(outlet, 0.0)
```

### 5.3 Flujo de Poiseuille con salida totalmente desarrollada (`Test/test_taylor_hood.py::test_poiseuille_is_exact`)

Caso exacto de referencia para verificar la salida y el caudal.

---

## 6. Validación

| Caso | Dónde | Qué comprueba |
|---|---|---|
| Stokes con fuerza de volumen lineal | `Test/test_stokes.py::test_linear_flow_with_body_force_is_exact` | Solución exacta con fuerza |
| Poiseuille nodalmente exacto y caudal conservado | `Test/test_stokes.py::test_poiseuille_is_nodally_exact_and_conserves_the_flow_rate` | PSPG y balance de caudal |
| Proyección viscosa frente al error de presión PSPG | `Test/test_stokes.py::test_viscous_projection_removes_the_pspg_pressure_error` | Consistencia de PSPG |
| Stokes convergente | `Test/test_stokes.py::test_exact_stokes_flow_converges` | Orden de convergencia |
| Cavidad de Stokes | `Test/test_stokes.py::test_lid_driven_cavity` | Caso estándar |
| Simetría frente al canal completo | `Test/test_stokes.py::test_symmetry_plane_reproduces_the_full_channel` | Condición de simetría |
| Navier-Stokes, cavidad Re = 100 | `Test/test_navier_stokes.py::test_lid_driven_cavity_re100_against_ghia` | Referencia de Ghia et al. (1982) |
| Navier-Stokes, Kovasznay | `Test/test_navier_stokes.py::test_kovasznay_flow_converges` | Solución analítica con inercia |
| Tangente frente a diferencias finitas | `Test/test_navier_stokes.py::test_tangent_against_finite_differences` | Jacobiano de Newton |
| Canal con inercia, totalmente desarrollado | `Test/test_navier_stokes.py::test_fully_developed_channel_is_exact_with_inertia` | Solución exacta |
| Ley de potencia y plug de Bingham | `Test/test_non_newtonian.py::test_power_law_channel`, `test_bingham_channel_has_a_plug` | Fluidos no newtonianos |
| Calentamiento viscoso en Couette | `Test/test_non_newtonian.py::test_viscous_heating_in_couette_flow` | Disipación viscosa |
| Taylor-Hood, Poiseuille exacto | `Test/test_taylor_hood.py::test_poiseuille_is_exact` | Malla cuadrática |
| Taylor-Hood, cavidad frente a Ghia | `Test/test_taylor_hood.py::test_lid_driven_cavity_against_ghia` | Malla cuadrática |
| Compresible, canal frente a lubricación | `Test/test_compressible.py::test_steady_channel_against_lubrication` | Flujo compresible |

Ejecución (desde la raíz del proyecto):

```bash
.venv/Scripts/python.exe -m pytest Test/test_stokes.py Test/test_navier_stokes.py Test/test_non_newtonian.py
```

---

## 7. Limitaciones y puntos a revisar

- **`setVelocity` está deshabilitado en `ff`:** la velocidad es una incógnita. Para imponer velocidades use
  `addBC_*` (ver sección 3). El método lanza un error si se llama.
- **`Stab` por defecto es `'PSPG'`**, pero con Taylor-Hood se anula automáticamente. Llamar a `setStabilization('PSPG')`
  sobre malla cuadrática da error.
- **Compresible:** solo con Taylor-Hood (plano, axisimétrico y 3D). Usa un $\rho_\text{ref}$ de escala para el acondicionamiento; no
  cambia la física si está bien escalado.
- **Atributo `rho` = 0 por defecto:** sin densidad no hay inercia (`setInertia` lo rechaza) ni término transitorio.
- **SUPG/PSPG y tau:** $\tau$ se mantiene constante en la tangente (práctica habitual). Medido en la cavidad con tapa, desde reposo y
  con Newton simple, 16×16, igual orden y Taylor-Hood: 4, 6 y 9 a 10 iteraciones a $Re$ = 10, 100 y 400. No hace falta la tangente completa.
- **Unidades:** el modelo no impone unidades. La presión de salida y las tracciones son las que se den en Pa.
