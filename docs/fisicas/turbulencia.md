# Turbulencia RANS: Spalart-Allmaras (`sa`) y k-ω SST (`sst`)

**Archivo fuente:** `Source/Physics/Turbulence.py`
**Clases:** `sa` (un modelo de una ecuación) y `sst` (dos ecuaciones, k-ω SST)
**Campos:** `nut` (variable de trabajo ν̃ de Spalart-Allmaras); `k`, `ln_omega` (log de ω) de SST; y `wall_distance` en ambos
**Nombre en acoplamientos (`CoupledPhysics`):** `turbulence`
**Uso:** siempre acoplada con la física de flujo: `Model(psc=[ff, sa])` o `Model(psc=[ff, sst])`

---

## 1. Qué resuelve a nivel físico

En flujo turbulento las ecuaciones de Navier-Stokes promediadas (RANS) añaden un término de **esfuerzos de Reynolds**
que no se conoce. La viscosidad turbulenta $\mu_t$ modela ese término con una **hipótesis de Boussinesq**: el esfuerzo se
comporta como una viscosidad efectiva. El fluido ve entonces

$$
\mu_\text{eff} = \mu + \mu_t
$$

y la física de flujo (`ff`) resuelve las ecuaciones promediadas con $\mu_\text{eff}$. La turbulencia (`sa` o `sst`)
calcula $\mu_t$ resolviendo sus propias ecuaciones de transporte. Ambas se resuelven a la vez, con Newton.

Las dos formulaciones:

| Modelo | Incógnitas | Ecuaciones | Viscosidad turbulenta |
|---|---|---|---|
| **Spalart-Allmaras** (`sa`) | $\tilde\nu$ | 1 | $\mu_t = \rho\,\tilde\nu\,f_{v1}(\chi)$ |
| **k-ω SST** (`sst`) | $k$, $\ln\omega$ | 2 | $\mu_t = \rho\,a_1 k / \max(a_1\omega,\,S F_2)$ |

Ninguno es DNS: **son modelos**, y cada uno tiene sus errores conocidos (ver sección 7).

### 1.1 Spalart-Allmaras (versión negativa, SA-neg)

Ecuación de la variable de trabajo $\tilde\nu$, sin el término de transición $f_{t2}$:

$$
\frac{D\tilde\nu}{Dt} = P - D + \frac{1}{\sigma}\left[\nabla\cdot\left((\nu + \tilde\nu f_n)\nabla\tilde\nu\right) + c_{b2}\,|\nabla\tilde\nu|^2\right]
$$

- **Si $\tilde\nu \ge 0$:** $P = c_{b1}\tilde S\,\tilde\nu$ y $D = c_{w1} f_w\,(\tilde\nu/d)^2$, con $f_n = 1$.
- **Si $\tilde\nu < 0$:** $P = c_{b1}(1 - c_{t3})\,W\,\tilde\nu$, $D = -c_{w1}(\tilde\nu/d)^2$, y
  $f_n = (c_{n1} + \chi^3)/(c_{n1} - \chi^3)$.

Definiciones auxiliares, con $\chi = \tilde\nu/\nu$ y $W$ el módulo de la vorticidad:

$$
f_{v1} = \frac{\chi^3}{\chi^3 + c_{v1}^3},
\qquad
f_{v2} = 1 - \frac{\chi}{1 + \chi f_{v1}},
\qquad
\bar S = \frac{\tilde\nu\,f_{v2}}{(\kappa d)^2},
\qquad
\tilde S = W + \bar S
$$

$f_w$ es la función de destrucción usual de Spalart-Allmaras, con el limitador de SA-neg. La distancia a la pared $d$ es la
mínima distancia a los segmentos rectos de las paredes.

**Constantes** (`Turbulence.py`): $c_{b1} = 0.1355$, $c_{b2} = 0.622$, $\sigma = 2/3$, $\kappa = 0.41$,
$c_{w1} = c_{b1}/\kappa^2 + (1 + c_{b2})/\sigma$, $c_{w2} = 0.3$, $c_{w3} = 2$, $c_{v1} = 7.1$, $c_{v2} = 0.7$, $c_{v3} = 0.9$,
$c_{t3} = 1.2$, $c_{n1} = 16$.

**Nota:** el `ConstRel` del código es la forma simplificada sin $f_n$ ni la versión negativa. La forma completa es la de esta sección.

### 1.2 k-ω SST (Menter 2003)

Dos ecuaciones, con $\omega$ en el logaritmo $g = \ln\omega$ (garantiza $\omega > 0$):

$$
\frac{Dk}{Dt} = \tilde P_k - \beta^* k\omega + \nabla\cdot\left((\nu + \sigma_k\nu_t)\nabla k\right)
$$

$$
\frac{Dg}{Dt} = \frac{\alpha S^2}{\omega} - \beta\omega + \nabla\cdot\left((\nu + \sigma_\omega\nu_t)\nabla g\right)
+ (\nu + \sigma_\omega\nu_t)|\nabla g|^2 + \frac{2(1 - F_1)\sigma_{\omega2}}{\omega}\,\nabla k\cdot\nabla g
$$

con

$$
\nu_t = \frac{a_1 k}{\max(a_1\omega,\; S F_2)},
\qquad
\tilde P_k = \min(\nu_t S^2,\; 10\beta^* k\omega),
\qquad
S = \sqrt{2 S_{ij}S_{ij}}
$$

Las constantes se mezclan con $F_1$ (función de mezcla entre el modelo k-ω en la capa límite, conjunto 1, y el k-ε exterior,
conjunto 2):

| Constante | Conjunto 1 | Conjunto 2 |
|---|---|---|
| $\sigma_k$ | 0.85 | 1.0 |
| $\sigma_\omega$ | 0.5 | 0.856 |
| $\beta$ | 0.075 | 0.0828 |
| $\alpha$ | 5/9 | 0.44 |

Con $\beta^* = 0.09$ y $a_1 = 0.31$. Ambos conjuntos usan la misma $\beta^*$.

**Por qué $\ln\omega$:** la variable $\omega$ en la pared cae de unos $10^6$ a unos $14$ en pocos nodos. Con $g = \ln\omega$ el
rango es manejable, y la segunda ecuación es la de $\omega$ dividida por $\omega$.

**Positividad de $k$:** la física exige que $k$ quede por encima de un suelo pequeño (`require_positive`): un $10^{-3}$ del
valor de entrada, para que $k = 0$ no sea un punto de quiebro del modelo. $k$ entra en las no linealidades por su parte positiva.

---

## 2. Cómo se configura

### 2.1 Modelo con Spalart-Allmaras

```python
from Source.Physics.FluidFlow import ff
from Source.Physics.Turbulence import sa

model = Model(name='canal', dim=2, mesh=mesh,
              mat=material('fluido', miu=mu, rho=rho), psc=[ff, sa])
fluid, turbulence = model.physics.fluid, model.physics.turbulence
fluid.setInertia(True)                         # RANS con inercia (Navier-Stokes promediadas)
turbulence.setWalls(wall_edges)                # ν̃ = 0 en las paredes y distancia d desde ellas
turbulence.coupleFlow()                        # μ + μ_t(ν̃) en la física de flujo
```

- `setWalls` impone $\tilde\nu = 0$ en las paredes y calcula la distancia $d$. **Es obligatorio** en `sa`.
- `coupleFlow` cambia la viscosidad de `ff` por la efectiva. Debe llamarse una vez.
- Por defecto $\tilde\nu$ empieza en $3\nu$ (un valor de corriente libre habitual).

### 2.2 Modelo con k-ω SST

```python
from Source.Physics.Turbulence import sst

model = Model(name='placa', dim=2, mesh=mesh,
              mat=material('X', miu=nu, rho=1.0), psc=[ff, sst])
fluid, turbulence = model.physics.fluid, model.physics.turbulence
fluid.setInertia(True)
fluid.setStabilization('SUPG')                  # habitual en la placa plana (ver ejemplo de test)
turbulence.setWalls(wall_edges)
turbulence.addBC_TurbulenceEdges(inlet, k_in, omega_in)
turbulence.coupleFlow()
```

- `setWalls` impone $k = 0$ y $\omega$ de pared en `add_terms`: $\omega_w = 60\nu/(\beta_1\,\Delta y^2)$, con $\Delta y$ la
  distancia del nodo vecino a la pared.
- Para SST hay que usar `globalization='pseudo-transient'`: Newton solo diverge desde el arranque.

### 2.2.1 Constantes, transporte turbulento de calor y especies

```python
turbulence.setConstants(kappa=0.37)                 # SA: cb1, cb2, sigma, kappa, cw2, cw3, cv1, ct3, cv2, cv3, cn1
turbulence.setConstants(beta1=0.09)                 # SST: beta_star, a1, sk1, sw1, beta1, alpha1, sk2, sw2, beta2, alpha2
model = Model(..., psc=[ff, sa, ht, mt])
turbulence.setTurbulentTransport(Pr_t=0.85, Sc_t=0.7, species=['A'])
```

- `setConstants` cambia las constantes del modelo (un nombre desconocido da error; $c_{w1}$ sale de $c_{b1}$, $c_{b2}$, $\sigma$ y $\kappa$). Los
  valores por defecto son los de siempre (`SA_DEFAULTS`, `SST_DEFAULTS`).
- `setTurbulentTransport` añade a la temperatura (física `ht` del mismo modelo) la conductividad $\rho C_p\,\nu_t/\mathrm{Pr}_t$ y a cada especie
  la difusividad $\nu_t/\mathrm{Sc}_t$, con $\nu_t$ del modelo de turbulencia (en SST, con $S$ de la velocidad calculada). Es un término puntual
  con derivadas automáticas, también en axisimétrico. Sin llamarlo, el calor y las especies son laminares.
- Si no se llama a `coupleFlow`, al construir el sistema sale un aviso: sin él el modelo de turbulencia no cambia el flujo.

### 2.3 Configuración del solver

```python
from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers

model.solverConfiguration(Study=StudyType.steady_state,
                          Type=ProblemType.nonlinear,
                          Method=SolverType.direct,
                          Solver=DirectSolvers.PARDISO,
                          globalization='pseudo-transient')   # obligatoria con SST
model.solve()
```

Siempre no lineal: la viscosidad efectiva depende de la solución.

---

## 3. Condiciones de contorno

### 3.1 Paredes

| Campo | Condición | Ecuación |
|---|---|---|
| Flujo | No deslizamiento (de `ff`) | $\mathbf{u} = \mathbf{0}$ |
| `sa`: $\tilde\nu$ | Dirichlet | $\tilde\nu = 0$ en $\Gamma_w$ |
| `sst`: $k$ | Dirichlet | $k = 0$ en $\Gamma_w$ |
| `sst`: $\ln\omega$ | Dirichlet | $\omega_w = 60\,\nu/(\beta_1\,\Delta y^2)$ en $\Gamma_w$, es decir, $\ln\omega_w = \ln\big(60\nu/(\beta_1\Delta y^2)\big)$ |

Con $\beta_1 = 0.075$ y $\Delta y$ la distancia del primer nodo off-wall. La malla debe tener $\Delta y^+ < 1$ para que el
modelo sea válido sin funciones de pared.

### 3.2 Entrada

| Método | Campo | Ecuación |
|---|---|---|
| `sa.addBC_TurbulenceEdges(edges, nut)` | $\tilde\nu$ | $\tilde\nu = \tilde\nu_\text{in}$. Valor habitual: 3 a 5 veces $\nu$ |
| `sst.addBC_TurbulenceEdges(edges, k, omega)` | $k$, $\ln\omega$ | $k = k_\text{in}$ y $\ln\omega = \ln\omega_\text{in}$ |

Para SST, valores habituales: $k_\text{in} = 1.5\,(I\,U)^2$ con la intensidad turbulenta $I$, y $\omega_\text{in} = k_\text{in}/\nu_{t,\text{in}}$
con el cociente $\nu_{t,\text{in}}/\nu$ que se elija (el ejemplo de `sst_flat_plate.py` lo fija con `ratio`).

### 3.3 Frontera de salida y de simetría

Las condiciones de la física de flujo (salida, simetría) no cambian. Las variables de turbulencia no tienen condición de
salida propia en el código: son transportadas por la convección del flujo, sin imponer valor en la frontera de salida.

### 3.4 Estabilización del transporte

Los dos modelos transportan sus variables con **SUPG** (`Stab = 'SUPG'`) y la velocidad calculada por el flujo.

---

## 4. Salidas útiles

| Atributo o método | Qué devuelve |
|---|---|
| `model.sol['eddy_viscosity']` (de `derived_fields`) | Viscosidad turbulenta nodal $\mu_t$ |
| `model.sol['omega']` (solo `sst`) | Valor de $\omega$ en los nodos |
| `turbulence.var['nut'].values` | $\tilde\nu$ nodal (solo `sa`) |
| `turbulence.var['k'].values` | $k$ nodal (solo `sst`) |
| `turbulence.eddyViscosity()` | $\mu_t$ calculado a demanda |

---

## 5. Ejemplos de uso

### 5.1 Canal turbulento con Spalart-Allmaras (`Example_Turbulent_Channel.py`)

Medio canal entre placas planas, con $\mathrm{Re}_\tau = 180$, 395 y 590. Fuerza de cuerpo unitaria, $\nu = 1/\mathrm{Re}_\tau$,
con lo que la velocidad sale en unidades de pared ($u^+ = u/u_\tau$, $y^+ = y\,\mathrm{Re}_\tau$). Malla agrupada hacia la pared
para que el primer nodo esté en $y^+ < 1$.

```python
model = Model(name=f'canal_{re_tau:.0f}', dim=2, mesh=mesh,
              mat=material('fluido', miu=1.0 / re_tau, rho=1.0), psc=[ff, sa])
fluid.setInertia(True)
fluid.addBC_NoSlipEdges(wall)
fluid.addBC_SymmetryEdges(mesh.boundary_edges(lambda x, y: y > 1 - 1e-9))
turbulence.setWalls(wall)
turbulence.coupleFlow()
```

### 5.2 Placa plana con SST (`Test/manual/sst_flat_plate.py`)

Placa plana con entrada de $k$ y $\omega$, salida de presión y `setWalls`, con el modelo SST. Es un caso manual
(no un test automático) para revisar la capa límite.

---

## 6. Validación

Tests en `Test/test_turbulence.py` (Spalart-Allmaras) y `Test/test_sst.py` (k-ω SST):

| Caso | Dónde | Qué comprueba |
|---|---|---|
| Distancia a la pared | `test_turbulence.py::test_wall_distance` | Distancia mínima a los segmentos rectos |
| Constantes como parámetros | `test_turbulence_options.py::test_constants_are_parameters`, `test_sa_kappa_moves_the_centreline_velocity_as_the_log_law_says` | Valores por defecto sin cambio; $\beta_1$ fija $\omega$ de pared; bajar $\kappa$ de 0.41 a 0.37 sube $U_c^+$ en 1.55 (la ley logarítmica da 1.58) |
| Aviso de `coupleFlow` | `test_turbulence_options.py::test_warning_of_a_turbulence_model_that_is_not_coupled` | SA y SST |
| Distancia en pared curva cuadrática | `test_turbulence_options.py::test_wall_distance_follows_a_curved_quadratic_wall` | Anillo con T6: error 5.0e-3 con las cuerdas, 5.3e-4 con la parábola muestreada en 8 (h = 0.3); 3.0e-3 y 2.7e-4 con h = 0.15 |
| Canal con calor frente a Kader (1981) | `test_turbulence_options.py::test_heated_channel_against_kader_with_sa`, `..._with_sst` | Flujo de calor uniforme: subcapa $T^+ = \mathrm{Pr}\,y^+$ a 4e-4; fuera de la zona amortiguadora ($y^+ > 30$) a 4.1 % ($Re_\tau$ = 180, Pr 0.71), 6.9 % (395, 0.71) y 11.1 % (180, Pr 7) con SA, y a 10.2 % con SST; $T^+$ del centro −4.1 %, −6.9 %, +10.5 % y −7.9 % |
| Calor = especies | `test_turbulence_options.py::test_turbulent_schmidt_equals_prandtl_for_a_passive_species` | Con $\mathrm{Sc}_t = \mathrm{Pr}_t$ y $D = \nu/\mathrm{Sc}$ el perfil de la especie es el de la temperatura, a 6e-14 |
| Canal turbulento | `test_turbulence.py::test_turbulent_channel` | Subcapa viscosa $u^+ = y^+$, ley de pared de Reichardt, centro frente a la DNS de Moser, Kim & Mansour (1999) |
| Límite laminar | `test_turbulence.py::test_laminar_limit` | Con $\tilde\nu$ nulo se recupera el flujo laminar |
| Tangente acoplada | `test_turbulence.py::test_tangent_of_the_coupled_model` | Jacobiano del sistema acoplado |
| Ley de viscosidad | `test_turbulence.py::test_eddy_viscosity_law` | $\mu_t = \rho\tilde\nu f_{v1}$ |
| Tangente SST | `test_sst.py::test_tangent` | Jacobiano |
| Canal frente a un solver independiente y la DNS | `test_sst.py::test_channel_against_an_independent_solver_and_the_dns` | Acuerdo con un solver 1D independiente escrito con $\omega$ como incógnita |
| Independencia de malla y de arranque | `test_sst.py::test_channel_does_not_depend_on_the_mesh_or_on_the_start` | Mismo resultado en distintas mallas y arranques |
| Campos y valores de pared | `test_sst.py::test_fields_and_wall_values` | $\omega$ de pared, $k = 0$ |
| Estado estacionario mantenido por el transitorio | `test_sst.py::test_steady_state_is_kept_by_the_transient_solver` | Consistencia del transitorio |

Ejecución (desde la raíz del proyecto):

```bash
.venv/Scripts/python.exe -u Test/test_turbulence.py
.venv/Scripts/python.exe -u Test/test_sst.py
```

---

## 7. Limitaciones y puntos a revisar

- **Son modelos, no DNS.** `test_sst.py` documenta que SST se queda **3 a 4 % bajo** en la velocidad del centro del canal,
  en cualquier malla, respecto a la DNS. Es una limitación del modelo, no de la implementación.
- **Sin funciones de pared:** la malla debe resolver la subcapa viscosa ($y^+ < 1$). Con mallas gruesas, los resultados
  cerca de la pared no son fiables.
- **SA sin término de transición:** $f_{t2}$ se omite; la transición laminar-turbulenta no se predice.
- **Distancia a la pared:** es la distancia a los segmentos de las aristas; una arista cuadrática (3 nodos) se muestrea en 8 segmentos a lo largo de su
  parábola, lo que baja el error de $O(h^2)$ a $O(h^3)$ (el anillo con T6: 10 veces menos). En una malla lineal solo hay cuerdas y en 3D las caras
  siguen siendo triángulos planos por sus nodos; la distancia a la geometría real (CAD) no se calcula.
- **Dependencia de la inicialización:** los dos modelos pueden converger a soluciones distintas según el arranque; la
- **SST en mallas cuadráticas fuera del canal.** La placa plana a $Re = 10^6$ cierra con Q4 (residuo 1e-11 en 205 iteraciones) y no con Q9 con las mismas incógnitas (el residuo se queda en 1e-2 en $\ln\omega$ y $k$, en el arranque de la capa límite). No son los `max`/`min` del modelo (probado con versiones suaves). Con SST fuera del canal, use Q4; en Q9/T6 el canal sí cierra.
  continuación desde un flujo laminar es lo habitual.
- **Suelo de $k$:** el suelo `1e-3 × k_in` altera ligeramente la solución cerca de la pared; el valor se elige para no
  cambiarla de forma apreciable.
- **Constantes:** se cambian con `setConstants` (ver 2.2.1); no hay ajuste automático.
- **Requiere `coupleFlow`:** si no se llama, la viscosidad turbulenta no entra en las ecuaciones de flujo; ahora avisa al construir el sistema.
  hace nada.
- **Sin superficie libre.** El transporte turbulento de calor y especies es opcional (`setTurbulentTransport`) y con número de Prandtl/Schmidt turbulento
  constante; la validación es un canal con flujo de calor uniforme frente a Kader (4 a 11 % fuera de la zona amortiguadora, 17 a 22 % en ella).
