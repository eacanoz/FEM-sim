# Viscoelasticidad: modos de polímero (`ve`)

**Archivo fuente:** `Source/Physics/Viscoelastic.py`
**Campos:** velocidad y presión de la física de flujo (`ff`), más uno o varios campos `b0`, `b1`, ... (raíz cuadrada de la
conformación de cada modo), y `G` si se usa DEVSS-G
**Nombre de los modos:** `polymer` (`model.physics.viscoelastic`)
**Clase:** `ve(physics)`, subclase de `physics` (`Source/Physics/Physics.py`), acoplada siempre con `ff`
(`Model(psc=[ff, ve])`)

---

## 1. Qué resuelve a nivel físico

Describe un fluido **viscoelástico**: además de la viscosidad, el polímero almacena energía elástica y tiene memoria. Se
modela con un conjunto de **modos**, cada uno con su viscosidad $\mu_m$ y su tiempo de relajación $\lambda_m$, sumados a un
solvente newtoniano de viscosidad $\mu_s$ (la de `ff`).

Tensión total:

$$
\boldsymbol\sigma = -p\,\mathbf{I} + 2\mu_s\,\boldsymbol\varepsilon(\mathbf{u}) + \sum_m \boldsymbol\tau_m,
\qquad
\boldsymbol\tau_m = \frac{\mu_m}{\lambda_m}\left(\mathbf{c}_m - \mathbf{I}\right)
$$

donde $\mathbf{c}_m$ es el **tensor de conformación** del modo, que describe cómo se estiran las cadenas. En reposo
$\mathbf{c} = \mathbf{I}$ y $\boldsymbol\tau = 0$.

Evolución del tensor de conformación, con $\mathbf{L}_{ab} = \partial u_a/\partial x_b$:

$$
\frac{D\mathbf{c}}{Dt} = \mathbf{L}\,\mathbf{c} + \mathbf{c}\,\mathbf{L}^T + f(\mathbf{c})
$$

con $\mathbf{E} = \mathbf{c} - \mathbf{I}$ y $\alpha$ el parámetro del modelo. Los modelos disponibles (`setModes(..., constitutive=)`):

| Modelo | $f(\mathbf{c})$ | Parámetro $\alpha$ | Observaciones |
|---|---|---|---|
| `'giesekus'` | $-(\mathbf{E} + \alpha\,\mathbf{E}^2)/\lambda$ | $0 < \alpha \le 1/2$ | $\alpha = 0$ es **Oldroyd-B** |
| `'ptt-linear'` | $-(1 + \alpha\,\mathrm{tr}\,\mathbf{E})\,\mathbf{E}/\lambda$ | $\varepsilon$, de 0.01 a 0.5 | Phan-Thien-Tanner lineal |
| `'ptt-exp'` | $-\exp(\alpha\,\mathrm{tr}\,\mathbf{E})\,\mathbf{E}/\lambda$ | $\varepsilon$ | Phan-Thien-Tanner exponencial |

La traza $\mathrm{tr}\,\mathbf{E}$ es la del tensor 3D: en flujo plano la componente fuera del plano vale 1; en
axisimétrico es $c_{\theta\theta}$. La ecuación que documenta el código (`ConstRel`) es la de Giesekus.

**Variable que se resuelve:** para evitar problemas de positividad cerca del reposo, la incógnita es $\mathbf{b}$ con
$\mathbf{c} = \mathbf{b}\,\mathbf{b}$ (raíz cuadrada simétrica). Su ecuación es

$$
\frac{D\mathbf{b}}{Dt} = \mathbf{L}\,\mathbf{b} + \mathbf{b}\,\mathbf{a} + \tfrac12\,f(\mathbf{c})\,\mathbf{b}^{-1},
\qquad
\mathbf{a} = \frac{\mathbf{b}\mathbf{L}^T - \mathbf{L}\mathbf{b}}{\mathrm{tr}\,\mathbf{b}}
$$

donde $\mathbf{a}$ es la parte antisimétrica que mantiene $\mathbf{b}$ simétrica. La solución de esta ecuación es hiperbólica (ver
sección 3).

**Efecto físico típico:** en una contracción, la elasticidad aumenta la caída de presión de entrada y forma vórtices de
esquina; en un capilar, cambia la pérdida de entrada respecto a un fluido inelástico con la misma curva de viscosidad.

### 1.1 Números adimensionales

- **Weissenberg** $Wi = \lambda\,\dot\gamma$ (cuánto se estira el polímero por el corte).
- **Deborah** $De = \lambda\,U/h$ en contracciones, con $U$ la velocidad media aguas abajo.

El código no calcula $Wi$ ni $De$: se obtienen de los parámetros `lam` y de la geometría del problema.

---

## 2. Cómo se configura

### 2.1 Creación del modelo

La física **necesita malla cuadrática** (Taylor-Hood) y la física de flujo:

```python
from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.Viscoelastic import ve
from Source.enums import ElementType

mesh = Mesh()
mesh.generate2DMesh((L, H), (nx, ny), ElementType.quadrilateral)    # debe ser malla cuadrática (Taylor-Hood); ver los ejemplos para cómo se genera

model = Model(name='contraccion', dim=2, mesh=mesh,
              mat=material('X', miu=mu_s),                       # μ_s, el solvente
              psc=[ff, ve])
flow, polymer = model.physics.fluid, model.physics.viscoelastic
```

Para axisimétrico, `Model(..., axisymmetric=True)`: la conformación tiene cuatro componentes (`nc = 4`).

### 2.2 Modos

```python
polymer.setModes([(mu_p, lam, alpha)], constitutive='giesekus')
polymer.setModes([(mu1, lam1, alpha), (mu2, lam2, alpha)], constitutive='giesekus')   # espectro
```

- Cada modo es una tupla `(mu, lam, alpha)`; sus incógnitas son `b0`, `b1`, ..., que empiezan en reposo.
- El solvente es `miu` del material (o `setViscosity` en `ff`); puede ser cero.

### 2.3 Estabilización DEVSS-G

```python
polymer.setDEVSS(mu_p)            # viscosidad auxiliar del orden de la del polímero
```

Necesaria con poco o ningún solvente: sin solvente la ecuación de momento pierde el término elíptico. DEVSS-G añade una
proyección continua $\mathbf{G}$ del gradiente de velocidad (ver sección 3.4). Con `0` se quita.

### 2.4 Difusión artificial

```python
polymer.setDiffusion(0.1, where=lambda x, y: ...)    # c ~ 0.01 a 1, opcional: zona cerca de la esquina
```

Introduce una pequeña difusión en la ecuación de $\mathbf{b}$, $\kappa = c\,h^2(1/\lambda + \dot\gamma)$, para capturar capas
delgadas a Wi alto. **Cambia la solución**, así que conviene limitarla a la zona donde hace falta.

Para saber cuánto: `polymer.diffusionEffect(medida)` mide `medida(model)` (una caída de presión, una tensión, un perfil) con la difusión, vuelve a
resolver el mismo modelo con $c = 0$ desde ese estado y devuelve `{'with', 'without', 'relative', 'converged'}`. El modelo conserva su solución con
la difusión. Si sin ella no converge (para eso se usa), `without` y `relative` son `None`. En un canal con $c = 1$ el efecto sobre la caída de presión es
de 8.4e-4, igual que comparando dos modelos por separado.

### 2.5 Temperatura (no isotermo)

```python
from Source.Physics.Rheology import arrhenius_shift

polymer.setTemperatureShift(arrhenius_shift(E_R, T_ref))   # a_T(T); campo 'T' del modelo
polymer.setViscousHeating(True, fraction=1.0)              # trabajo del polímero como calor
flow.setViscousHeating()                                    # disipación del solvente
```

- Con superposición tiempo-temperatura, $\lambda(T) = a_T(T)\,\lambda$ y $\mu(T) = a_T(T)\,\mu$. El módulo $G = \mu/\lambda$ no cambia.
- El modelo completo es `Model(psc=[ff, ht, ve])`.
- `fraction = 1`: la elasticidad es entrópica y todo el trabajo del polímero se vuelve calor. `fraction < 1`: parte se
  almacena como energía.

### 2.6 Otras herramientas

| Método | Uso |
|---|---|
| `polymer.setWeissenberg(factor)` | Multiplica todos los $\lambda$: continuación en Wi, conservando el estado anterior |
| `polymer.setSource(f, mode=0)` | Fuente dada en la ecuación de $\mathbf{b}$ (solo para soluciones fabricadas) |
| `polymer.developed(L, hoop=0, mode=0, T=None)` | Estado estacionario $\mathbf{b}$ de un flujo homogéneo con gradiente $\mathbf{L}$ |
| `polymer.inelasticEquivalent(solvent)` | Ley de viscosidad inelástica con la misma curva de corte que el polímero |
| `polymer.energy_balance(mode=0)` | Indicador del error del balance de energía libre (ver sección 4) |

### 2.7 Configuración del solver

```python
from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers

model.solverConfiguration(Study=StudyType.steady_state,
                          Type=ProblemType.nonlinear,            # siempre no lineal
                          Method=SolverType.direct,
                          Solver=DirectSolvers.PARDISO,
                          globalization='pseudo-transient')       # habitual para arrancar desde reposo
model.solve()
```

En transitorio: `timeScheme='BDF2'` o Euler implícito. **No admite Crank-Nicolson** (el código lo rechaza).

---

## 3. Condiciones de contorno

### 3.1 Velocidad y presión (de `ff`)

Las condiciones de velocidad, no deslizamiento, simetría, salida y tracción son las de la física de flujo
(ver el documento de [flujo de fluidos](flujo_fluidos.md)). Se aplican con `flow.addBC_*`.

### 3.2 Entrada del polímero (`addBC_InflowEdges`)

$$
\mathbf{b} = \mathbf{b}_\infty(\mathbf{L}_\text{in}) \quad \text{en la entrada } \Gamma_\text{in}
$$

donde $\mathbf{b}_\infty(\mathbf{L})$ es el estado estacionario de la ecuación de $\mathbf{b}$ para un gradiente de velocidad constante
$\mathbf{L}$ (un flujo homogéneo que ya está desarrollado). Se calcula con `polymer.developed`.

```python
polymer.addBC_InflowEdges(inlet, lambda x, y: [[0.0, -2.0 * U_in * y / H**2], [0.0, 0.0]])
```

El gradiente se da como función de las coordenadas, en la forma $\mathbf{L}(x, y)$ de 2×2. Con un perfil de Poiseuille
$u = U(1 - y^2)$ en el canal, $\partial u/\partial y$ es la componente `[0][1]`.

Si la entrada **no está desarrollada** (un fundido que entra en reposo, un perfil calculado antes), se dan los valores de $\mathbf{b}$:

```python
polymer.addBC_InflowEdges(inlet, values=lambda x, y: polymer.developed([[0.0, 0.0], [0.0, 0.0]]))   # entra en reposo
```

`values(x, y)` da un arreglo `(nc,)` para todos los modos o `(modos, nc)`; se imponen en los vértices de las caras, tal cual (`setWeissenberg` y
`setTemperatureShift` no los cambian). Un fundido en reposo que entra en un canal desarrolla su tensión a lo largo de él como el arranque de una cortadura
simple durante el tiempo $x/U(y)$: frente a esa solución exacta, el error de $\tau_{xy}$ y de $N_1$ baja a segundo orden (7.4 %, 1.9 % y 0.43 % en $\tau_{xy}$ con
20×4, 40×8 y 80×16).

Justificación: la ecuación de $\mathbf{b}$ es **hiperbólica** (el polímero se transporta con el flujo), así que solo hace
falta el valor en la entrada; el resto se obtiene por transporte.

### 3.3 Salida del polímero (`addBC_OutletEdges`)

$$
\left(-p\,\mathbf{I} + 2\mu_s\,\boldsymbol\varepsilon(\mathbf{u})\right)\cdot\mathbf{n} = -p_0\,\mathbf{n}
\quad\text{en } \Gamma_\text{out},
\qquad \text{sin imponer } \boldsymbol\tau\cdot\mathbf{n}
$$

La tracción de salida de `ff` incluye la del polímero. Con `polymer.addBC_OutletEdges(outlet)` el término $\boldsymbol\tau\cdot\mathbf{n}$
se resta de esa tracción natural. Así, la presión dada es la de un flujo desarrollado, sin el efecto del polímero en la
frontera. Ver el ejemplo de la contracción para el uso conjunto con `flow.addBC_OutletEdges(outlet, 0.0)`.

### 3.4 DEVSS-G (condición interna, no de frontera)

No es una condición de contorno, sino un término de la formulación. La proyección $\mathbf{G}$ satisface

$$
\int \boldsymbol\psi:\left(\mathbf{G} - \nabla\mathbf{u}\right) = 0
$$

y la ecuación de momento recibe

$$
\int \mu_a\left(\nabla\mathbf{u} + \nabla\mathbf{u}^T - \mathbf{G} - \mathbf{G}^T\right):\nabla\mathbf{v}
$$

Este término se anula cuando $\mathbf{G} = \nabla\mathbf{u}$, así que no cambia la solución en el límite de malla fina.

### 3.5 Difusión artificial (condición interna)

$\int \kappa\,\nabla N\cdot\nabla\mathbf{b}$ en la ecuación de $\mathbf{b}$, con $\kappa$ de la sección 2.4. No tiene condición de
contorno propia; cambia la solución mientras $c > 0$.

### 3.6 Positividad (restricción del solver)

El solver rechaza cualquier estado en el que $\mathbf{b}$ no sea definida positiva. Una $\mathbf{b}$ indefinida también
eleva al cuadrado a una conformación, pero es una solución espúrea.

---

## 4. Salidas útiles

| Atributo o método | Qué devuelve |
|---|---|
| `model.sol['polymer_stress']` | Tensión del polímero nodal, suma de los modos `(xx, xy, yy[, tt])` |
| `polymer.stress(mode)` | Tensión de un modo concreto |
| `polymer.var['b0'].values` | Valores nodales de $\mathbf{b}$ del modo 0 |
| `polymer.developed(L, ...)` | $\mathbf{b}$ de un flujo homogéneo |
| `polymer.energy_balance(mode)` | Indicador $\lvert P - D - F\rvert / \lvert P\rvert$ del balance de energía libre |
| `polymer.inelasticEquivalent(mu_s)` | Ley de viscosidad para `ff.setViscosityLaw`, en un flujo sin polímero |

**Balance de energía libre:** $\psi = \frac{\mu}{2\lambda}(\mathrm{tr}\,\mathbf{c} - \ln\det\mathbf{c} - n)$, con
$D\psi/Dt = \boldsymbol\tau:\nabla\mathbf{u} - \mathcal{D}$. El indicador compara la potencia del esfuerzo con la disipación
y el flujo que transporta la convección. **No es una prueba de exactitud**: baja con la malla, pero una solución razonable
con un 1 % de error en malla gruesa da un valor parecido a una solución errónea. Conviene seguirlo en la continuación y en
el refinamiento de malla.

**Viscosidad inelástica equivalente:** `polymer.inelasticEquivalent(mu_s)` da una ley de viscosidad con la misma curva de
corte estacionaria del modelo viscoelástico. Comparar ambos casos aísla el efecto de la elasticidad.

---

## 5. Ejemplos de uso

### 5.1 Contracción plana 4:1 (`Example_Viscoelastic_Contraction.py`)

Canal de semialtura $H = 4h$ reducido a $h$, flujo reptante, Oldroyd-B con $\beta = 1/9$ (fluido de Boger). Se calcula la
corrección de Couette $C = \Delta P_\text{entrada}/(2\tau_w)$ y la longitud del vórtice de esquina.

```python
polymer.setModes([(mu_p, de * h / U, ALPHA)])
polymer.setDEVSS(mu_p)
flow.addBC_OutletEdges(outlet, 0.0)
polymer.addBC_OutletEdges(outlet)
polymer.addBC_InflowEdges(inlet, lambda x, y: [[0.0, -2.0 * U_in * y / H**2], [0.0, 0.0]])
```

Para cada $De$, la solución continúa desde el valor anterior. Compara con Alves et al. (2003) en
`Test/manual/contraction_alves.py`.

### 5.2 Reómetro capilar multimodo (`Example_Viscoelastic_Rheometer.py`)

Espectro de cuatro modos Giesekus (ilustrativo) con un 5 % de solvente, geometría axisimétrica. Se compara con
`inelasticEquivalent` para aislar el efecto de la elasticidad en la pérdida de entrada.

### 5.3 No isotermo (`Example_Viscoelastic_NonIsothermal.py`)

Polímero con superposición tiempo-temperatura tipo Arrhenius, calentamiento viscoso y modelo `Model(psc=[ff, ht, ve])`.

### 5.4 Cuadernos

`Ejemplo_Cilindro_VE.ipynb` (cilindro en canal) y `Ejemplo_Contraccion_VE.ipynb`.

---

## 6. Validación

Tests en `Test/test_viscoelastic.py` y `Test/test_viscoelastic_thermal.py`:

| Caso | Dónde | Qué comprueba |
|---|---|---|
| Entrada en reposo que se desarrolla | `test_viscoelastic_limits.py::test_an_inflow_at_rest_develops_as_the_start_up_of_shear` | $\tau_{xy}$ y $N_1$ frente al arranque de cortadura simple, segundo orden |
| Entrada con valores explícitos | `test_viscoelastic_limits.py::test_explicit_inflow_values_are_the_developed_state_when_they_are` | Igual que el gradiente a 1e-12; forma comprobada |
| Informe de la difusión | `test_viscoelastic_limits.py::test_diffusion_effect_report` | Igual que dos modelos por separado; el modelo conserva su solución |
| Intervalo de los parámetros | `test_viscoelastic_limits.py::test_mode_parameters_are_checked` | Aviso de Giesekus fuera de $0 \le \alpha \le 1/2$ y de PTT con $\varepsilon < 0$ |
| Tasa de $\mathbf{b}$ = tasa de la conformación | `test_rate_of_b_is_the_rate_of_the_conformation` | Formulación de la raíz |
| Tangente de Newton | `test_tangent`, `test_tangent_in_a_time_step` | Jacobiano |
| Couette (exacto) | `test_couette_is_exact` | Flujo homogéneo, solución exacta |
| Estado espúreo rechazado | `test_a_spurious_root_is_rejected` | Positividad de $\mathbf{b}$ |
| Continuación en Wi | `test_continuation_in_weissenberg` | Continuación |
| Canal, segundo orden | `test_channel_converges_at_second_order` | Convergencia |
| Solución fabricada | `test_manufactured_solution` | Fuentes |
| Funciones viscométricas de Giesekus | `test_giesekus_viscometric_functions` | Viscosidad y primera diferencia de esfuerzos normales frente a Bird, Armstrong & Hassager |
| Flujos homogéneos frente a integración independiente | `test_homogeneous_flows_against_an_independent_integration` | Estado de `developed` |
| Arranque de Couette | `test_start_up_of_couette` | Transitorio |
| Tangente axisimétrica | `test_axisymmetric_tangent` | Caso axisimétrico |
| Tubo | `test_pipe` | Axisimétrico |
| Dos modos idénticos equivalen a uno | `test_two_identical_modes_are_one` | Espectro |
| Espectro en cizalla oscilatoria | `test_spectrum_in_oscillatory_shear` | Módulos dinámicos |
| Canal sin solvente | `test_channel_without_solvent` | DEVSS-G |
| Cilindro en canal | `test_cylinder_in_a_channel` | Caso con obstáculo |
| Contracción plana | `test_plane_contraction` | Tendencia de la corrección de entrada con De |
| Viscosidad inelástica equivalente | `test_inelastic_equivalent_has_the_same_flow_curve` | Misma curva de viscosidad |
| Tangente con difusión artificial | `test_tangent_with_artificial_diffusion` | Jacobiano con $\kappa$ |
| Difusión en esquina reentrante | `test_diffusion_extends_the_reach_at_a_reentrant_corner` | Efecto de la difusión |
| Indicador de energía | `test_energy_balance_falls_with_the_mesh_and_marks_a_wrong_solution` | Comportamiento del indicador |
| Salidas de los modos | `test_output_of_the_modes` | `stress`, `sol` |
| Térmico: tangente | `test_viscoelastic_thermal.py::test_tangent` | Jacobiano con temperatura |
| Térmico: isotermo desplazado | `test_viscoelastic_thermal.py::test_uniform_temperature_is_the_shifted_isothermal_flow` | Límite a temperatura uniforme |
| Térmico: Couette calentado | `test_viscoelastic_thermal.py::test_heated_couette_against_a_boundary_value_problem` | Problema de contorno de referencia |

Ejecución (desde la raíz del proyecto):

```bash
.venv/Scripts/python.exe -u Test/test_viscoelastic.py
.venv/Scripts/python.exe -u Test/test_viscoelastic_thermal.py
```

---

## 7. Limitaciones y puntos a revisar

- **Solo Taylor-Hood:** `add_terms` rechaza mallas lineales. La conformación se aproxima con elementos lineales en malla
  cuadrática.
- **Sin Crank-Nicolson:** el código lanza error si se pide. Usar BDF2 o Euler implícito.
- **La entrada fija la solución:** por defecto el valor de $\mathbf{b}$ en la entrada es el del flujo homogéneo desarrollado. Si el flujo de entrada no está
  desarrollado, use `values=` (ver 3.2) o una entrada más larga aguas arriba.
  flujo de entrada no está desarrollado, el resultado queda condicionado.
- **Difusión artificial:** cambia la solución en la zona donde actúa. `diffusionEffect(medida)` da el efecto sobre cualquier medida resolviendo de nuevo con $c = 0$.
- **Hinchamiento:** `Example_Viscoelastic_Contraction.py` solo da una estimación (método de Tanner), pero el hinchamiento real se calcula con
  [superficie libre](superficie_libre.md) sobre un modelo `psc=[ff, ve]` (`Example_Die_Swell.py`: Giesekus $\alpha = 0.2$, $\beta = 1/9$ hasta $Wi = 3$).
- **Indicador de energía:** es un indicador, no una prueba (ver sección 4).
- **Modelo de Giesekus restringido:** $0 \le \alpha \le 1/2$. Fuera de ese intervalo `setModes` avisa (`UserWarning`): el modelo no es físicamente aceptable.
- **`setSource` es solo para soluciones fabricadas:** un modelo físico no tiene fuente en la ecuación de $\mathbf{b}$.
- **Temperatura:** la superposición tiempo-temperatura usa el campo `T` del modelo; sin ese campo la física da error.
- **Ecuación de referencia:** el `ConstRel` del código documenta la forma de Giesekus; las formas PTT se describen en la
  sección 1 con el código de `conformation_rate`.
