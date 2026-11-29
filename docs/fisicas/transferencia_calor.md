# Transferencia de calor (`ht`)

**Archivo fuente:** `Source/Physics/HeatTransfer.py`
**Nombre de campo:** `T` (temperatura, en °C)
**Nombre en acoplamientos (`CoupledPhysics`):** `heat`
**Clase:** `ht(physics)`, subclase de `physics` (`Source/Physics/Physics.py`)

---

## 1. Qué resuelve a nivel físico

Esta física resuelve la **ecuación de la energía** para un medio sólido o fluido, con conducción de Fourier, convección
forzada por un campo de velocidad, fuentes volumétricas y almacenamiento térmico:

$$
\rho C_p \left( \frac{\partial T}{\partial t} + \mathbf{u}\cdot\nabla T \right) = \nabla\cdot(k\,\nabla T) + Q
$$

En estudios estacionarios (`StudyType.steady_state`) desaparece el término temporal y, sin convección, la ecuación
queda en la forma que la propia clase documenta como `ConstRel`:

$$
\nabla\cdot(k\,\nabla T) + Q = 0
$$

Ley constitutiva: **Fourier**, $\mathbf{q} = -k\,\nabla T$.

| Símbolo | Significado | Unidades típicas |
|---|---|---|
| $T$ | Temperatura (campo incógnita) | °C (ver nota sobre unidades) |
| $\rho$ | Densidad | kg/m³ |
| $C_p$ | Calor específico a presión constante | J/(kg·K) |
| $k$ | Conductividad térmica (constante o función de $T$) | W/(m·K) |
| $\mathbf{u}$ | Velocidad de convección (opcional) | m/s |
| $Q$ | Fuente volumétrica de calor (p. ej. calor de reacción) | W/m³ |

Los términos capacitivo ($\rho C_p$), de convección y de conducción se ensamblan en `add_terms`. Las condiciones de
contorno (Dirichlet, flujo, convección, radiación) se añaden en `build_system` a través de `facet_bcs` o de las
condiciones nodales.

**Nota sobre unidades:** el modelo trabaja con temperaturas en °C. La única parte que necesita Kelvin es la radiación
(ley de Stefan-Boltzmann); la clase convierte internamente con `KELVIN_OFFSET = 273.15`. Las leyes de conductividad
$k(T)$ reciben la temperatura en °C, tal como está almacenada en el campo.

---

## 2. Cómo se configura

### 2.1 Creación del modelo

La física se activa al crear el `Model` con `psc`. Puede usarse sola o acoplada con otras físicas que comparten malla:

```python
from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.HeatTransfer import ht
from Source.enums import ElementType

mesh = Mesh()
mesh.generate2DMesh((1.0, 0.5), (40, 20), ElementType.quadrilateral)

model = Model(name='placa', dim=2, mesh=mesh,
              mat=material('Medio', k=2.0, rho=5.0, Cp=1.0),
              psc=ht)
heat = model.physics.heat      # o model.physics si solo hay una física
```

Para acoplamientos, `psc` es una lista (p. ej. `psc=[ff, ht]` para convección natural, o `psc=[ht, mt]` para calor de
reacción). Dentro de un modelo acoplado la física se accede como `model.physics.heat`.

### 2.2 Material

Los parámetros vienen de `material` (`Source/Material.py`):

| Parámetro | Uso en `ht` | Obligatorio |
|---|---|---|
| `k` | Conductividad $k$ (constante). Se usa en la difusión si no hay `setConductivityLaw`. | Sí |
| `rho` | Densidad. Con `Cp` forma $\rho C_p$ (capacidad y coeficiente de convección). | Sí |
| `Cp` | Calor específico. | Sí |

Internamente:

- `C_const = rho * Cp` (convección, SUPG)
- `K_const = k` (difusión)
- `M_const = rho * Cp` (término transitorio)
- `F_const = 0` (fuente $Q$; se puede reasignar escribiendo `heat.F_const`, ver sección 7)

### 2.3 Conductividad variable con la temperatura

```python
import jax.numpy as jnp
heat.setConductivityLaw(lambda T: 1.0 + 0.002 * T)              # k(T)
heat.setConductivityLaw(lambda T, c: 1.0 + 0.5 * c,
                        depends_on=('T', 'A'))                    # k depende de otro campo (acoplado)
heat.setConductivityLaw(None)                                     # vuelve a k constante
```

- La función debe escribirse con `jax.numpy` (se traza y se deriva automáticamente).
- Reemplaza la conductividad del material y convierte el problema en **no lineal**: use
  `ProblemType.nonlinear` en `solverConfiguration`.

### 2.4 Convección (velocidad del fluido)

Para que el calor sea arrastrado por un flujo:

```python
model.physics.setVelocity('u')          # velocidad calculada por la física de flujo 'ff' del mismo modelo
model.physics.setStabilization('SUPG')  # estabilización recomendada para convección dominante
```

`setVelocity` acepta además un número (1D), un vector constante (2D), una función de las coordenadas o un array en los
puntos de Gauss. Llamar a `setVelocity` activa la convección.

Si `Convection = False` (valor por defecto hasta que se llama a `setVelocity`), solo hay conducción.

### 2.5 Condiciones iniciales

```python
heat.initField('T', 20.0)                 # valor constante
heat.initField('T', lambda x, y: 20.0 + y)  # función de las coordenadas del nodo
```

### 2.6 Configuración del solver

```python
from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers

model.solverConfiguration(Study=StudyType.steady_state,
                          Type=ProblemType.linear,        # nonlinear si hay k(T), radiación o h(T)
                          Method=SolverType.direct,
                          Solver=DirectSolvers.PARDISO)
model.solve()
```

Para transitorio:

```python
model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.linear,
                          Method=SolverType.iterative, Solver=IterativeSolvers.BiCGSTAB,
                          timeStep=0.05, totalTime=16, timeScheme='theta')
```

---

## 3. Condiciones de contorno

Hay dos formas de aplicarlas: **sobre aristas** (2D, y en 1D se usa el borde) o **sobre nodos** por id (1D). Las
aristas se obtienen con `mesh.boundary_edges(...)`, que acepta un filtro, p. ej. `lambda x, y: x < 1e-12`.

### 3.1 Dirichlet (temperatura impuesta)

| Método (2D, aristas) | Método (1D, nodo) | Descripción |
|---|---|---|
| `addBC_TemperatureEdges(edges, T)` | `addBC_Temperature(id, T)` | Fija $T$ en todos los nodos de las aristas. `T` puede ser número o función `T(x, y)`. |

Ecuación sobre la frontera Dirichlet $\Gamma_D$:

$$
T = T_0(\mathbf{x}) \quad \text{en } \Gamma_D
$$

En el sistema se impone como grado de libertad fijo: la fila de cada nodo restringido se sustituye por una identidad
($T_i = T_0$, ver `Source/Simulation/System.py`).

### 3.2 Flujo de calor (Neumann)

| Método (2D) | Método (1D) | Descripción |
|---|---|---|
| `addBC_HeatFluxEdges(edges, q_flux)` | `addBC_HeatFlux(id, q_flux)` | Flujo que **sale** del dominio [W/m²]: $q = -k\,\partial T/\partial n$ con $n$ hacia fuera. Un valor positivo extrae calor. |

Ejemplo de verificación de signo: con $T = 2x + 1$ en $x = L_x$ y $k = 1$, el flujo saliente es $q = -2$.

Ecuación sobre la frontera de flujo $\Gamma_N$, con $\mathbf{n}$ normal saliente:

$$
-k\,\frac{\partial T}{\partial n} = q_0 \quad \text{en } \Gamma_N
$$

Es la condición natural de Neumann: en la forma débil aparece como término de frontera $\int_{\Gamma_N} N_i\,q_0\,d\Gamma$.
Con $q_0 = 0$ la frontera queda aislada.

### 3.3 Convección (Newton / Robin)

| Método (2D) | Método (1D) | Descripción |
|---|---|---|
| `addBC_ConvectionEdges(edges, h_c, T_ext)` | `addBC_Convection(id, h_c, T_ext)` | Flujo saliente $q = h_c\,(T - T_\text{ext})$ [W/m²]. `h_c` puede ser número o función $h_c(T)$ (no lineal). |

Ecuación sobre la frontera convectiva $\Gamma_C$ (condición de Robin):

$$
-k\,\frac{\partial T}{\partial n} = h_c\,(T - T_\text{ext}) \quad \text{en } \Gamma_C
$$

Con $h_c$ constante es lineal; si $h_c = h_c(T)$ el término de frontera es no lineal y se resuelve con Newton. En la forma
débil aporta $\int_{\Gamma_C} h_c\,N_i\,N_j\,d\Gamma$ a la matriz y $\int_{\Gamma_C} h_c\,T_\text{ext}\,N_i\,d\Gamma$ al vector.

### 3.4 Radiación

| Método (2D) | Método (1D) | Descripción |
|---|---|---|
| `addBC_RadiationEdges(edges, epsilon, T_ext)` | `addBC_Radiation(id, epsilon, T_ext)` | Radiación hacia el entorno a $T_\text{ext}$: $q = \varepsilon\sigma(T^4 - T_\text{ext}^4)$, con $\sigma = 5.6704\cdot10^{-8}$ W/(m²·K⁴). |

La radiación se implementa como convección con coeficiente $h(T)$ calculado con temperaturas absolutas. El problema es
no lineal: use `ProblemType.nonlinear`.

Ecuación sobre la frontera radiante $\Gamma_R$, con temperaturas absolutas $T_K = T + 273.15$:

$$
-k\,\frac{\partial T}{\partial n} = \varepsilon\,\sigma\left(T_K^4 - T_{\text{ext},K}^4\right) = h_r(T)\,(T - T_\text{ext}) \quad \text{en } \Gamma_R
$$

con

$$
h_r(T) = \varepsilon\,\sigma\left(T_K^3 + T_{\text{ext},K}\,T_K^2 + T_K\,T_{\text{ext},K}^2 + T_{\text{ext},K}^3\right)
$$

La igualdad se cumple porque $T_K^4 - T_{\text{ext},K}^4 = (T_K - T_{\text{ext},K})(T_K^3 + \dots)$ y la diferencia
$T_K - T_{\text{ext},K}$ coincide con $T - T_\text{ext}$. Por eso el flujo es el mismo en °C y en K.

### 3.5 Condiciones que varían en el tiempo

Para transitorios con rampas o pulsos, `setBCTime(field, edges, f)` (heredado de `physics`) multiplica por $f(t)$ las
condiciones ya definidas sobre esas aristas. En estacionario se ignora.

Con esto, cada condición pasa a ser $T = f(t)\,T_0$ (Dirichlet), $-k\,\partial_n T = f(t)\,q_0$ (flujo) o
$-k\,\partial_n T = f(t)\,h_c\,(T - T_\text{ext})$ (convección). Una condición no lineal (función del campo) no se escala.

---

## 4. Salidas útiles

| Método | Qué devuelve |
|---|---|
| `heat.boundaryFlux(edges, rate=None)` | Flujo de calor que **entra** al dominio a través de las aristas [W por unidad de profundidad]. Multiplica por $2\pi$ en axisimétrico. Útil sobre aristas Dirichlet (una pared calentada). |

Con `rate` (derivada temporal del vector solución) se incluye el almacenamiento de los elementos de frontera en transitorio.

Para el número de Nusselt en convección natural, el ejemplo `Example_Natural_Convection.py` usa
`heat.boundaryFlux(hot)` sobre la pared caliente.

---

## 5. Ejemplos de uso

### 5.1 Conducción 1D con condiciones Dirichlet y Newton (verificación)

Ver `Test/test_analytic.py`: `test_linear_profile_dirichlet` (perfil lineal exacto) y `test_newton_convection_exact`
(Dirichlet en $x=0$, convección en $x=L$).

### 5.2 Reactor con calor de reacción (`Example_Reactive_Heat.py`)

```python
model = Model(name='Reactor_placa', dim=2, mesh=mesh,
              mat=material('Medio', k=2.0, rho=5.0, Cp=1.0), psc=[ht, mt])
heat, mass = model.physics.heat, model.physics.mass
heat.Convection = False

feed = mesh.boundary_edges(lambda x, y: x < 1e-12)
walls = mesh.boundary_edges(lambda x, y: y < 1e-12 or y > 0.5 - 1e-12)
heat.addBC_TemperatureEdges(feed, 25.0)
heat.addBC_ConvectionEdges(walls, 4.0, 25.0)
```

El calor de reacción entra como término fuente $Q = -\Delta H\,r$ en la física `mt`, acoplado con `ht` en el mismo modelo.

### 5.3 Convección natural (`Example_Natural_Convection.py`)

```python
model = Model(name='cavidad', dim=2, mesh=mesh,
              mat=material('aire', miu=0.71, rho=1.0, Cp=1.0, k=1.0), psc=[ff, ht])
heat = model.physics.heat
model.physics.setVelocity('u')
model.physics.setStabilization('SUPG')
heat.addBC_TemperatureEdges(hot, 1.0)
heat.addBC_TemperatureEdges(cold, 0.0)
```

### 5.4 Transitorio 1D con flujo nulo en la salida (`Simulation_time_dependent.py`)

```python
model = Model(name='1D_Conductivity_HDPE', dim=1, mesh=mesh1D,
              mat=material('HDPE', k=0.07, miu=1, rho=1, Cp=1), psc=ht)
model.physics.addBC_Temperature(id=mesh1D.boundaries['inlet'], T=40)
model.physics.addBC_HeatFlux(id=mesh1D.boundaries['outlet'], q_flux=0)
model.physics.Convection = False
model.physics.initField('T', 150)
```

---

## 6. Validación

| Caso | Dónde | Qué comprueba |
|---|---|---|
| Perfil lineal con Dirichlet | `Test/test_analytic.py::test_linear_profile_dirichlet` | Solución exacta en 1D |
| CG + iLU sobre el mismo caso | `Test/test_analytic.py::test_linear_profile_iterative_cg` | Solver iterativo |
| Convección tipo Newton | `Test/test_analytic.py::test_newton_convection_exact` | Condición de Robin |
| Coeficiente de radiación | `Test/test_analytic.py::test_radiation_coefficient_uses_kelvin` | $h(T)(T-T_\text{ext}) = \varepsilon\sigma(T_s^4 - T_\text{ext}^4)$ con Kelvin |
| Convección SUPG | `Test/test_convection_supg.py` | Estabilización de la convección |
| Convección natural (Vahl Davis) | `Example_Natural_Convection.py` | Número de Nusselt frente a referencia, $Ra = 10^3$–$10^6$ |
| Cuadernos de referencia | `Test/heat_transfer_dirichlet.ipynb`, `heat_transfer_natural_conv.ipynb`, `heat_transfer_radiation.ipynb` | Casos de cuaderno |

Ejecución de los tests (desde la raíz del proyecto):

```bash
.venv/Scripts/python.exe -m pytest Test/test_analytic.py
```

---

## 7. Limitaciones y puntos a revisar

- **Fuente:** se asigna con `heat.setSource(valor)` (número o función de las coordenadas). El atributo `Pe` se eliminó: nunca se usaba y no podía dar un Péclet real sin longitud característica.
- **`ρ Cp(T)`:** `heat.setHeatCapacityLaw(lambda T: ...)` (escrita con `jax.numpy`) reemplaza la capacidad constante en el término transitorio y en la convección. Forma no conservativa $\rho C_p(T)(T_t + v\cdot\nabla T)$, con la tangente completa. Límites: velocidad dada (no un campo del flujo), sin SUPG, sin ALE, sin Crank–Nicolson (Euler o BDF2). Pruebas: constante = sin ley (1e-9), método de líneas independiente (transitorio), `solve_bvp` (convección estacionaria, 3e-3) y tangente frente a diferencias finitas.
ho C_p(T)(T_t + v\cdot
abla T)$, con la tangente completa. Límites: velocidad dada (no un campo del flujo), sin SUPG, sin ALE, sin Crank–Nicolson (Euler o BDF2). Pruebas: constante = sin ley (1e-9), método de líneas independiente (transitorio), `solve_bvp` (convección estacionaria, 3e-3) y tangente frente a diferencias finitas.
- **Unidades:** el modelo no impone unidades; son responsabilidad del usuario. Solo la radiación convierte a Kelvin.
- **Condiciones por nodo vs. por arista:** en 2D conviene usar las variantes `*Edges`; los métodos por id son para 1D.
