# Transporte de especies químicas (`mt`)

**Archivo fuente:** `Source/Physics/MassTransfer.py`
**Campos:** una concentración por especie (`A`, `B`, ..., en mol/m³), escalar y lineal
**Nombre en acoplamientos (`CoupledPhysics`):** `mass`
**Clase:** `mt(physics)`, subclase de `physics` (`Source/Physics/Physics.py`)

---

## 1. Qué resuelve a nivel físico

Describe el **transporte de una o varias especies químicas** disueltas o mezcladas en un medio: difusión,
convección por un campo de velocidad, reacciones químicas y fuentes externas. Cada especie tiene su propia ecuación de
balance de masa:

$$
\frac{\partial c_s}{\partial t} + \mathbf{u}\cdot\nabla c_s = \nabla\cdot\left(D_s\,\nabla c_s\right) + \sum_k \nu_{s,k}\,r_k(\mathbf{c}, T) + S_s
$$

| Símbolo | Significado | Unidades típicas |
|---|---|---|
| $c_s$ | Concentración de la especie $s$ (incógnita) | mol/m³ |
| $D_s$ | Difusividad de la especie | m²/s |
| $\mathbf{u}$ | Velocidad de convección (de Darcy, ff, o constante) | m/s |
| $\nu_{s,k}$ | Coeficiente estequiométrico de la especie $s$ en la reacción $k$ (negativo si es reactivo) | — |
| $r_k$ | Velocidad de la reacción $k$ | mol/(m³·s) |
| $S_s$ | Fuente externa volumétrica (inyección de la especie) | mol/(m³·s) |

Cada reacción sigue una ley de Arrhenius con orden de reacción:

$$
r_k = k_{0,k}\,\exp\!\left(-\frac{E_{R,k}}{T_K}\right)\prod_s c_s^{\,n_{s,k}}
$$

donde $T_K$ es la temperatura en kelvin, $E_{R,k} = E_k/R$ en K, y $n_{s,k}$ el orden de la especie $s$ en la reacción $k$.

**Calor de reacción:** si la reacción tiene entalpía $\Delta H_k$ (J/mol, negativa si es exotérmica), libera
$-\Delta H_k\,r_k$ [W/m³] hacia la temperatura del modelo. Para eso el modelo debe incluir la física de calor
(`psc=[ht, mt]`), ver el documento de [transferencia de calor](transferencia_calor.md).

La concentración se trunca a un mínimo ($10^{-12}$) antes de elevarla a un orden no entero, para que no aparezcan valores
negativos. Con esa truncación la derivada es cero donde el truncamiento está activo.

**Nota:** el término de convección $\mathbf{u}\cdot\nabla c_s$ solo aparece si la física tiene velocidad (`setVelocity`).

---

## 2. Cómo se configura

### 2.1 Creación del modelo y especies

```python
from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.MassTransfer import mt
from Source.enums import ElementType

mesh = Mesh()
mesh.generate2DMesh((1.0, 0.5), (40, 20), ElementType.quadrilateral)

model = Model(name='reactor', dim=2, mesh=mesh, mat=material('medio'), psc=mt)
mass = model.physics.mass           # o model.physics si solo hay una física

mass.setChemSpecies('A', 'Reactivo A')    # nombre de campo y nombre descriptivo
mass.setChemSpecies('C', 'Producto C')
```

- Hay que declarar **cada especie** con `setChemSpecies` antes de fijar su difusividad, sus condiciones o sus reacciones.
- El primer argumento es el nombre del campo; el segundo, el nombre descriptivo.

### 2.2 Difusividad

```python
mass.setDiffusivity('A', 1e-9)                              # constante [m2/s]
mass.setDiffusivity('A', lambda x, y: ...)                  # función de las coordenadas
mass.setDiffusivity('A', lambda T: 1e-3 * jnp.exp(0.02 * T),
                    depends_on=('T',))                      # D(T): requiere la física de calor
mass.setDiffusivity('A', lambda A, C: ...,
                    depends_on=('A', 'C'))                  # D(c): depende de las concentraciones
```

- Con `depends_on` la difusividad es una **ley** escrita con `jax.numpy`. El problema se vuelve **no lineal**.
- Sin `depends_on`, la difusividad es un número o una función de las coordenadas.
- Cada especie necesita difusividad: si falta, la física da error al ensamblar.

### 2.3 Velocidad de convección

```python
mass.setVelocity(u_gp)              # array de puntos de Gauss, p. ej. desde darcy (flow.physics.velocity())
mass.setStabilization('SUPG')       # estabilización para convección dominante
```

Como en calor, `setVelocity` activa la convección. La velocidad puede venir de la física de Darcy, de `ff` o de un
campo del modelo.

### 2.4 Fuentes externas

```python
mass.setSource('A', 5.0)                    # mol/(m³·s), número o función de (x, y)
```

Un valor positivo produce la especie. Va como término de la derecha de la ecuación.

### 2.5 Reacciones

```python
mass.addReaction(stoich={'A': -1, 'C': 1},          # estequiometría: reactivo negativo, producto positivo
                 k0=3.0e4,                           # factor preexponencial [1/s] (orden 1 global)
                 E_R=2000.0,                         # E/R [K]
                 T='T',                              # campo de temperatura (°C) del mismo modelo
                 order={'A': 1},                     # orden de cada especie (por defecto, 0)
                 dH=-50e3)                           # entalpía de reacción [J/mol], opcional
```

- `T` puede ser un número en **kelvin** (cinética isoterma) o el **nombre del campo de temperatura** (en °C, se convierte a K
  internamente). Si hay `dH`, debe usarse el nombre del campo.
- Se pueden añadir varias reacciones; todas se acoplan a través de la misma ley puntual.
- Las especies que no están en `order` tienen orden 0.

### 2.6 Configuración del solver

```python
from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers

model.solverConfiguration(Study=StudyType.steady_state,
                          Type=ProblemType.nonlinear,      # lineal solo sin reacciones ni leyes de D
                          Method=SolverType.direct,
                          Solver=DirectSolvers.PARDISO)
model.solve()
```

Las reacciones con $c^n$ (órdenes distintos de cero) y las leyes de $D$ hacen el problema **no lineal**. Usar
`ProblemType.nonlinear` en esos casos.

---

## 3. Condiciones de contorno

Son condiciones por especie, sobre aristas (2D) o nodos (1D). Cada especie tiene las suyas.

### 3.1 Concentración impuesta (Dirichlet)

| Método (2D, aristas) | Método (1D, nodo) | Descripción |
|---|---|---|
| `addBC_ConcentrationEdges(edges, 'A', C0)` | `addBC_Concentration(id, 'A', C0)` | Fija $c_A$ en los nodos. `C0` es un número o una función $C_0(x, y)$. |

Ecuación:

$$
c_s = C_{0,s}(\mathbf{x}) \quad \text{en } \Gamma_{C,s}
$$

Ejemplo del reactor: la alimentación fija $c_A = 1$ y $c_C = 0$ en el borde de entrada.

### 3.2 Flujo de la especie (Neumann)

| Método (2D) | Descripción |
|---|---|
| `addBC_FluxEdges(edges, 'A', flux)` | Flujo de la especie que **sale** del dominio [mol/(m²·s)] |

Ecuación, con $\mathbf{n}$ saliente:

$$
-D_s\,\frac{\partial c_s}{\partial n} = J_{s,0} \quad \text{en } \Gamma_{J,s}
$$

Un valor positivo saca la especie del dominio; uno negativo la mete. En la forma débil aparece como
$\int_{\Gamma_{J,s}} J_{s,0}\,N_i\,d\Gamma$.

### 3.3 Transferencia de película (Robin)

| Método (2D) | Descripción |
|---|---|
| `addBC_MassTransferEdges(edges, 'A', k_m, C_ext)` | Transferencia con el medio exterior a $C_\text{ext}$ |

Ecuación, con $\mathbf{n}$ saliente:

$$
-D_s\,\frac{\partial c_s}{\partial n} = k_m\,(c_s - C_\text{ext}) \quad \text{en } \Gamma_{R,s}
$$

Es el flujo saliente de la película: positivo cuando la concentración del dominio es mayor que la exterior. Ejemplo del
test: con $k_m = 4$ y $C_\text{ext} = 3.5$, un valor de $c = 3$ en la frontera da un flujo saliente de $4\,(3 - 3.5) = -2$
(entrada).

### 3.4 Salida sin difusión (sin flujo)

| Método (1D) | Descripción |
|---|---|
| `addBC_Outflow(id, 'A')` | Flujo nulo de la especie: $\partial c/\partial n = 0$ |

Es la condición de salida de la especie por el borde: no hay difusión a través de ese nodo, solo convección.

### 3.5 Fronteras sin condición

Si una frontera no tiene condición de una especie, el flujo de esa especie por ella es nulo (natural).

---

## 4. Salidas útiles

| Atributo o método | Qué devuelve |
|---|---|
| `model.sol['A']` | Concentración nodal de la especie `A` (mol/m³) |
| `model.sol` | Diccionario con todas las especies |
| `model.physics.mass.Diffusivities` | Difusividades declaradas |
| `model.physics.mass.reactions` | Reacciones declaradas |

Para el **calor de reacción** en el modelo acoplado, el campo `T` recibe la fuente $-\Delta H\,r$ directamente.

---

## 5. Ejemplos de uso

### 5.1 Convección-difusión-reacción 1D (`MassTransferSimulation.py`)

Tres especies `A`, `B`, `C` en un dominio 1D con convección a velocidad constante $v = 1$ m/s, entrada con
concentraciones fijas y salida sin difusión. Reacción $A + B \to C$ de orden 1 en $A$ y en $B$, a $T = 300$ K.

```python
model = Model(name='Diff_reaction_problem', dim=PD, mesh=Mesh1, mat=Mat1, psc=mt)
mass = model.physics.mass
mass.setChemSpecies('A', 'Component A')          # y lo mismo para B y C
mass.setDiffusivity('A', 1)
mass.physics.Convection = True                  # convección con velocidad vel = 1.0
mass.vel = 1.0
mass.addBC_Concentration(0, 'A', 30)
mass.addBC_Outflow(outlet, 'A')
mass.addReaction({'A': -1, 'B': -1, 'C': 1}, k0=10, E_R=500, T=300,
                 order={'A': 1, 'B': 1, 'C': 0})
```

El ejemplo asigna `Convection` y `vel` directamente; el método recomendado es `setVelocity` (sección 2.3).

### 5.2 Reactor exotérmico con calor (`Example_Reactive_Heat.py`)

```python
model = Model(name='Reactor_placa', dim=2, mesh=mesh, mat=material('Medio', k=k_cond, rho=rho_cp, Cp=1.0), psc=[ht, mt])
mass.setChemSpecies('A', 'A'); mass.setDiffusivity('A', D)
mass.addReaction({'A': -1, 'C': 1}, k0=k0, E_R=E_R, T='T', order={'A': 1}, dH=-Q)
mass.addBC_ConcentrationEdges(feed, 'A', 1.0)
```

### 5.3 Transporte pasivo en un flujo de Darcy (`Example_Darcy_Transport.py`)

Trazador que entra por una franja de la pared y lo arrastra la velocidad de Darcy.

```python
transport.physics.setChemSpecies('A', 'trazador')
transport.physics.setDiffusivity('A', D)
transport.physics.setVelocity(u_gp)
transport.physics.setStabilization('SUPG')
transport.physics.addBC_ConcentrationEdges(inlet_band, 'A', 1.0)
```

---

## 6. Validación

Tests en `Test/test_species.py` y `Test/test_multifield_diffusion.py`:

| Caso | Dónde | Qué comprueba |
|---|---|---|
| Difusión con reacción de primer orden | `test_species.py::test_diffusion_first_order_reaction_converges_with_order_two` | Convergencia de la solución |
| Convección-difusión-reacción | `test_species.py::test_convection_diffusion_reaction_exponentials` | Solución exacta en exponenciales |
| Suma estequiométrica en reacción de segundo orden | `test_species.py::test_second_order_reaction_conserves_stoichiometric_sums` | Conservación de átomos |
| Jacobiano con derivadas cruzadas | `test_species.py::test_jacobian_with_cross_derivatives_matches_finite_differences` | Tangente de Newton |
| Decaimiento transitorio con difusividades distintas | `test_species.py::test_transient_species_decay_with_different_diffusivities` | Solución transitoria |
| Reacción-difusión 2D (solución fabricada) | `test_species.py::test_reaction_diffusion_2d_manufactured_order_two` | Fuentes y segundo orden |
| Flujo y transferencia de película en aristas | `test_species.py::test_edge_conditions_2d_flux_and_film_transfer` | Convención de signos de las aristas |
| Errores de especie o difusividad ausentes | `test_species.py::test_clear_errors_for_missing_species_or_diffusivity` | Mensajes de error |
| Difusividad dependiente de la concentración | `test_multifield_diffusion.py::test_concentration_dependent_diffusivity_is_exact_by_kirchhoff` | Solución exacta por transformación de Kirchhoff |
| Difusividad dependiente de la temperatura | `test_multifield_diffusion.py::test_diffusivity_depending_on_temperature_converges_to_the_exact_profile` | Convergencia |
| Reactor acoplado con leyes | `test_multifield_diffusion.py::test_coupled_reactor_with_laws_converges_and_differs_from_constants` | Acoplamiento |
| Conservación de masa transitoria con D(c) | `test_multifield_diffusion.py::test_transient_conserves_mass_with_concentration_dependent_diffusivity` | Balance de masa |

Ejecución (desde la raíz del proyecto):

```bash
.venv/Scripts/python.exe -m pytest Test/test_species.py Test/test_multifield_diffusion.py
```

---

## 7. Limitaciones y puntos a revisar

- **Tensor de difusión constante:** `setDiffusivity('A', D)` acepta una matriz simétrica definida positiva (dim×dim), constante, sin `depends_on`. No hay tensor que dependa de la posición o de otros campos. Con SUPG, el parámetro usa la difusividad a lo largo de la línea de corriente `v·D·v/|v|²`; con SUPG en elementos cuadráticos se rechaza (el residuo no sería consistente). Prueba: `Test/test_transport_extensions.py` (orden 2 con solución manufacturada).
- **Velocidad obligatoria para convección:** sin `setVelocity` la especie solo difunde y reacciona.
- **Todas las especies usan el mismo modelo de convección** (la velocidad del modelo), no hay velocidades distintas por especie.
- **Suelo suave de la reacción:** la concentración pasa por $\tfrac12\left(c+\sqrt{c^2+4\varepsilon^2}\right)$ con $\varepsilon = 10^{-12}$ antes de elevarla a un orden no entero. Coincide con $c$ lejos de cero y nunca da negativos; a diferencia del recorte anterior, su derivada no se anula, así que un reactivo agotado conserva la tangente.
- **Calor de reacción:** solo sale a la física de calor del mismo modelo, y solo si el campo de temperatura se da por nombre.
- **Signos de la transferencia:** los métodos `addBC_FluxEdges` y `addBC_MassTransferEdges` usan la convención de flujo
  saliente. Un valor negativo mete la especie en el dominio.
