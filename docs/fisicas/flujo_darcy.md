# Flujo en medio poroso de Darcy (`darcy`)

**Archivo fuente:** `Source/Physics/Darcy.py`
**Campo:** presión `p` (Pa); la velocidad de Darcy `u` se deriva del gradiente de presión
**Nombre en acoplamientos (`CoupledPhysics`):** `flow`
**Clase:** `darcy(physics)`, subclase de `physics` (`Source/Physics/Physics.py`)

---

## 1. Qué resuelve a nivel físico

Describe el **flujo lento de un fluido a través de un medio poroso** (arena, roca, suelo, un lecho de partículas o una
capa filtrante). A la escala de los poros el flujo es muy lento, así que la inercia se desprecia y la velocidad es
proporcional al gradiente de presión: es la **ley de Darcy**.

$$
\mathbf{u} = -\frac{\kappa}{\mu}\left(\nabla p - \rho\,\mathbf{g}\right)
$$

Conservación de masa del fluido, con almacenamiento y fuentes:

$$
S\,\frac{\partial p}{\partial t} + \nabla\cdot\mathbf{u} = Q
$$

Juntas, dan la ecuación de la presión que resuelve la clase:

$$
S\,\frac{\partial p}{\partial t} - \nabla\cdot\left(\frac{\kappa}{\mu}\left(\nabla p - \rho\,\mathbf{g}\right)\right) = Q
$$

(La cadena `ConstRel` del código: `S dp/dt - ∇.((κ/μ)(∇p - ρ g)) == Q`.)

| Símbolo | Significado | Unidades típicas |
|---|---|---|
| $p$ | Presión del fluido (incógnita) | Pa |
| $\mathbf{u}$ | Velocidad de Darcy (velocidad aparente, promediada sobre el medio) | m/s |
| $\kappa$ | Permeabilidad intrínseca, número, función de $(x, y)$ o tensor | m² |
| $\mu$ | Viscosidad dinámica del fluido | Pa·s |
| $\rho$ | Densidad del fluido (solo con gravedad) | kg/m³ |
| $\mathbf{g}$ | Vector gravedad | m/s² |
| $S$ | Almacenamiento específico (compresibilidad del fluido y de la matriz) | 1/Pa |
| $Q$ | Fuente volumétrica: volumen inyectado por unidad de volumen y tiempo | 1/s |

**Lectura física:** la velocidad de Darcy es el caudal por unidad de área de la sección total (no la velocidad real en
los poros). Por eso $\mathbf{u}$ entra después como convección en el transporte de especies o de calor.

**Signo de $Q$:** con $\mathbf{u}$ la velocidad de Darcy, $\nabla\cdot\mathbf{u} = Q$. Un $Q > 0$ es una **fuente**
(fluido que aparece dentro del medio, p. ej. una inyección); un $Q < 0$ es un sumidero (extracción).

**Gravedad:** la combinación $\nabla p - \rho\mathbf{g}$ hace que, en reposo ($\mathbf{u} = 0$), la presión siga la
hidrostática $\nabla p = \rho\mathbf{g}$.

---

## 2. Cómo se configura

### 2.1 Creación del modelo

```python
from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.Darcy import darcy
from Source.enums import ElementType

mesh = Mesh()
mesh.generate2DMesh((2.0, 1.0), (80, 40), ElementType.quadrilateral)

flow = Model(name='darcy', dim=2, mesh=mesh,
             mat=material('arenisca', kappa=1e-10, miu=1e-3),
             psc=darcy)
flow.physics.setPermeability(lambda x, y: 1e-10 / 100 if (x - 1)**2 + (y - 0.5)**2 < 0.2**2 else 1e-10)
```

Parámetros de `material` usados por `darcy`:

| Parámetro | Uso | Por defecto |
|---|---|---|
| `kappa` | Permeabilidad $\kappa$ | 1.0 |
| `miu` | Viscosidad $\mu$ | 1.0 |
| `rho` | Densidad $\rho$ (solo si hay gravedad) | 0.0 |

### 2.2 Permeabilidad

```python
flow.physics.setPermeability(1e-10)                      # constante, isótropa
flow.physics.setPermeability(lambda x, y: ...)           # heterogénea: función de las coordenadas
flow.physics.setPermeability(np.array([[kxx, kxy],
                                       [kxy, kyy]]))    # tensor (dim, dim), anisótropa
```

- Un tensor se usa como $\mathbf{u} = -\frac{1}{\mu}\,\mathbf{K}\,(\nabla p - \rho\mathbf{g})$, con $\mathbf{K} = \kappa$ (tensor).
- El tensor debe ser un array 2D y **no** una función.

### 2.3 Viscosidad y gravedad

```python
flow.physics.setViscosity(1e-3)                          # Pa·s
flow.physics.setGravity((0.0, -9.81), rho=1000.0)        # rho opcional; por defecto, la del material
```

Sin `setGravity`, el término $\rho\mathbf{g}$ no aparece.

### 2.4 Almacenamiento y fuentes (transitorio)

```python
flow.physics.setStorage(1e-9)           # S [1/Pa]
flow.physics.setSource(lambda x, y: ...) # Q [1/s], número o función de las coordenadas
```

- Sin `setStorage` la ecuación es estacionaria (el término $S\,\partial_t p$ desaparece).
- `setSource` admite un número o una función de las coordenadas: positivo para inyección, negativo para extracción.

### 2.5 Configuración del solver

```python
from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers

flow.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear,
                         Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
flow.solve()
```

La física es lineal en $p$ (sin gravedad no lineal ni coeficientes que dependan de $p$), así que basta `ProblemType.linear`.

---

## 3. Condiciones de contorno

Son condiciones sobre la presión (Dirichlet) o sobre la velocidad normal (flujo). Sobre aristas, con `addBC_*Edges`.
Las fronteras sin condición son **impermeables** ($\mathbf{u}\cdot\mathbf{n} = 0$), por la forma débil.

### 3.1 Presión impuesta (Dirichlet)

| Método (2D, aristas) | Método (1D, nodo) | Descripción |
|---|---|---|
| `addBC_PressureEdges(edges, p)` | `addBC_Pressure(id, p)` | Fija $p$ en los nodos de las aristas. `p` es un número o una función $p(x, y)$. |

Ecuación:

$$
p = p_0(\mathbf{x}) \quad \text{en } \Gamma_p
$$

Ejemplo del repositorio: presión de entrada $p = \Delta p$ en $x = 0$ y presión de salida $p = 0$ en $x = L$. El flujo
resultante sale de la diferencia de presión, con $\bar u = \dfrac{\kappa}{\mu}\dfrac{\Delta p}{L}$ en el medio homogéneo.

### 3.2 Velocidad normal impuesta (flujo)

| Método (2D, aristas) | Método (1D, nodo) | Descripción |
|---|---|---|
| `addBC_NormalVelocityEdges(edges, u_n)` | `addBC_NormalVelocity(id, u_n)` | Velocidad normal saliente $u_n$ [m/s]. Positiva sale del dominio; negativa es una inyección. |

Ecuación, con $\mathbf{n}$ saliente:

$$
\mathbf{u}\cdot\mathbf{n} = u_n \quad \text{en } \Gamma_u
$$

En la forma débil aparece como término de frontera $\int_{\Gamma_u} u_n\,N_i\,d\Gamma$, la misma convención que el flujo de
la física de calor. Para una frontera impermeable no hay que escribir nada.

### 3.3 Frontera impermeable (por defecto)

$$
\mathbf{u}\cdot\mathbf{n} = 0
$$

Es la condición natural del problema: no hay que llamar a ningún método para obtenerla.

### 3.4 Gravedad

Con `setGravity`, la condición de contorno se aplica sobre la presión, pero la velocidad incluye el término $\rho\mathbf{g}$.
Un contorno con presión fija $p_0$ en una columna de agua tiene la hidrostática $p = p_0 + \rho g (y_0 - y)$.

---

## 4. Salidas útiles

| Atributo o método | Qué devuelve |
|---|---|
| `flow.sol['p']` | Presión nodal (Pa) |
| `flow.sol['u']` | Velocidad de Darcy nodal (m/s), `(n_nodos, dim)`; se añade tras la resolución estacionaria |
| `flow.physics.velocity(at='gauss')` | Velocidad en los puntos de Gauss `(nel, ngp, dim)`: la forma que usa el transporte en la misma malla |
| `flow.physics.velocity(at='nodes')` | Velocidad nodal por proyección L² |

### 4.1 Velocidad para el transporte

En el mismo malla, el transporte de especies o de calor usa la velocidad de Darcy como convección:

```python
transport.physics.setVelocity(flow.physics.velocity())   # puntos de Gauss, misma malla
transport.physics.setStabilization('SUPG')
```

Ecuación del transporte (convección-difusión) con esa velocidad: $\mathbf{u}\cdot\nabla c = \nabla\cdot(D\nabla c)$ (estacionaria),
con $D$ la difusividad.

### 4.2 Caudal a través de una frontera

Caudal saliente $\int_\Gamma \mathbf{u}\cdot\mathbf{n}\,d\Gamma$ (por unidad de profundidad en 2D). En el ejemplo se calcula a mano
con la velocidad del elemento de cada arista, y debe coincidir en entrada y salida:

$$
Q_\text{in} + Q_\text{out} \approx 0 \quad \text{(sin fuentes ni almacenamiento)}
$$

---

## 5. Ejemplos de uso

### 5.1 Canal con inclusión poco permeable y transporte (`Example_Darcy_Transport.py`)

Canal de $2\times1$ m con una inclusión circular de permeabilidad 100 veces menor. Flujo de Darcy con presión fija a
la entrada y a la salida, paredes impermeables. Después, una especie entra por una franja de la pared izquierda y la
velocidad de Darcy la arrastra (convección-difusión con SUPG). La pluma se abre al rodear la inclusión.

```python
flow = Model(name='darcy', dim=2, mesh=mesh, mat=material('arenisca', kappa=KAPPA, miu=MU), psc=darcy)
flow.physics.setPermeability(permeability)
flow.physics.addBC_PressureEdges(inlet, DP)
flow.physics.addBC_PressureEdges(outlet, 0.0)
flow.solve()

transport.physics.setVelocity(flow.physics.velocity())
```

### 5.2 Verificación

Los casos con solución exacta (fuente, presión lineal, inyección, hidrostática) están en los tests de la sección 6.

---

## 6. Validación

Los tests de la física están en `Test/test_fluids_foundation.py` (etapa 9 del plan de fluidos):

| Caso | Dónde | Qué comprueba |
|---|---|---|
| Darcy 1D con fuente | `test_darcy_1d_with_source` | Solución exacta con fuente |
| Darcy 2D con presión lineal, tensor y gravedad | `test_darcy_2d_linear_pressure_with_tensor_permeability_and_gravity` | Presión lineal exacta; permeabilidad tensorial; $\rho\mathbf{g}$ |
| Inyección y hidrostática | `test_darcy_injection_and_hydrostatics` | Condición de flujo normal impuesto y reposo hidrostático |
| Transporte convectado por Darcy | `test_darcy_velocity_convects_heat_and_species` | La velocidad en puntos de Gauss equivale a una velocidad constante equivalente |
| Presión cuadrática | `test_quadratic_pressure_gains_one_order` | T3/Q4 orden 2 y T6/Q9 orden 3.8 en la presión; velocidad L2 de orden 1 y 2 |
| $\kappa(p)$ | `test_permeability_law_against_the_exact_1d_solution` | Transformada de Kirchhoff 1D exacta ($\kappa = \kappa_0 e^{ap}$): Q4 orden 4, T3 orden 1.7 |
| $\kappa(p)$ con gravedad y ley constante | `test_permeability_law_in_a_hydrostatic_column_and_with_a_constant_law` | Hidrostática sin flujo con $\kappa(p)$; ley constante = sin ley (1e-9) |
| Caudal conservativo | `test_outflow_is_conservative_where_the_nodal_velocity_is_not` | `outflow` exacto a 1e-12 en T3, T6, Q4 y Q9; el trapecio de la velocidad nodal pierde hasta 5 % |

Ejecución (desde la raíz del proyecto):

```bash
.venv/Scripts/python.exe -m pytest Test/test_fluids_foundation.py -k darcy
```

---

## 7. Limitaciones y puntos a revisar

- **Elementos cuadráticos (T6, Q9 probados)** ya funcionan: `generate2DMesh(..., order=2)` da presión exacta para un campo cuadrático y
  orden de convergencia una unidad mayor (el tipo `ShapeFunctionType.linear` del campo es solo una etiqueta).
- **Sin estabilización propia:** la presión de Darcy es escalar y no sufre el problema de inf-sup del flujo de Stokes.
- **`setViscosity` solo admite un número:** una función o un arreglo da `TypeError` (la viscosidad es constante en la resolución).
- **$\kappa(p)$:** `flow.physics.setPermeabilityLaw(lambda p: 1e-12 * jnp.exp(-3e-8 * p))` (jax, isotropa, Newton con tangente exacta;
  `ProblemType.nonlinear`). No se combina con un tensor (error). **Sin $\kappa(\text{deformación})$:** necesita acoplar un campo de
  desplazamiento y es una decisión de modelo, no de esta física.
- **Velocidad nodal por proyección:** `velocity(at='nodes')` es una proyección L², exacta para presión lineal, pero
  no conserva la masa: integrada a lo largo de una frontera pierde entre 0.4 % y 5 % del caudal. Para balances use
  `flow.physics.outflow(aristas)`, que sale del residuo de Galerkin y es exacto a redondeo en una frontera de presión fija
  (régimen estacionario; los nodos no deben compartir faceta con una frontera de velocidad impuesta). No hay recuperación de tipo
  Raviart–Thomas: ningún postproceso la pide.
- **Convención de signos del caudal en el ejemplo:** el ejemplo suma los flujos salientes de entrada y de salida, que
  deben dar cero. El caudal de entrada sale negativo, así que conviene tenerlo en cuenta en un postproceso propio.
- **Sin interfaz explícita de unidades:** el modelo no comprueba unidades; $\kappa$ en m² y $\mu$ en Pa·s son
  responsabilidad del usuario.
