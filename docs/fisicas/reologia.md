# Reología: leyes de viscosidad, deslizamiento y ecuación de estado

Fuente: `Source/Physics/Rheology.py`. Las leyes se conectan a la física de flujo (`ff`, ver [flujo de fluidos](flujo_fluidos.md)) con `setViscosityLaw`, `addBC_SlipLawEdges` y `setDensityLaw`. El ajuste de parámetros a datos medidos está en `Source/Physics/Fitting.py` (documento aparte).

## 1. Qué resuelve

Un fluido newtoniano tiene una viscosidad constante. Los polímeros fundidos y muchos fluidos industriales no: la viscosidad depende de la velocidad de deformación y de la temperatura, y en algunos casos de la presión. `Rheology.py` define esas dependencias como leyes que se evalúan en cada punto de integración.

Tres grupos de leyes:

1. **Viscosidad generalizada** $\mu(\dot\gamma, T)$ (fluidos newtonianos generalizados). Ley de potencia, Carreau-Yasuda, Cross, Cross-WLF, Bingham, Herschel-Bulkley, y modificadores de temperatura (Arrhenius, exponencial).
2. **Deslizamiento en pared** $\tau(u_s)$: relación entre la tensión de fricción en la pared y la velocidad de deslizamiento. Deslizamiento de Navier (lineal) y de ley de potencia (Hatzikiriakos).
3. **Ecuación de estado pvT** de Tait de dos dominios (`TaitPVT`): volumen específico $v(p, T)$ para la compresibilidad del fundido en el empaque.

La velocidad de deformación es $\dot\gamma = \sqrt{2\,\varepsilon:\varepsilon}$, con $\varepsilon = \tfrac12(\nabla u + \nabla u^T)$. En cizalla simple, $\dot\gamma = |du/dy|$.

## 2. Cómo se configura

### Viscosidad

```python
from Source.Physics.Rheology import CarreauYasuda, CrossWLF, Cross, Arrhenius, Newtonian

flow.setViscosityLaw(CarreauYasuda(mu0=3000, mu_inf=0, lam=0.5, n=0.35))
flow.setViscosityLaw(CrossWLF(n=0.27, tau_star=3e4, D1=1e13, D2=263.15, A1=28.0, A2=51.6))  # necesita el campo 'T'
```

- `setViscosityLaw(law, temperature='T', fields=None)` añade la ley a la física de flujo. La ley se evalúa con $\dot\gamma^2$ y con los campos que necesita:
  - Si `law.uses_temperature` es verdadero, lee el campo `temperature` (por defecto `'T'`, de la física de calor en el mismo modelo: `Model(psc=[ff, ht])`). Otro nombre sirve, por ejemplo `'nut'` para la viscosidad turbulenta.
  - Si `law.uses_pressure` es verdadero (Cross-WLF con `D3`), lee también el campo `'p'`.
  - Una ley de varios campos se declara con `fields=(...)`, por ejemplo `('k', 'ln_omega', 'wall_distance')` para k-ω SST.
- El problema pasa a ser **no lineal**: usar `ProblemType.nonlinear`.
- Las leyes que adelgazan con la cizalla convergen mejor si se arranca desde una solución newtoniana: resolver primero con `setViscosity` y luego activar la ley.
- La viscosidad de un campo calculado se consulta con `law.viscosity(gamma_dot, T)`, que devuelve un array para tablas y gráficos (sin resolver el modelo).

### Deslizamiento en pared

```python
from Source.Physics.Rheology import NavierSlip, PowerSlip

flow.addBC_SlipLawEdges(wall_edges, NavierSlip(beta=1e4))
flow.addBC_SlipLawEdges(wall_edges, PowerSlip(k=2e4, m=0.5, tau_c=0.0))
```

- `addBC_SlipLawEdges(edges, law)` impone la velocidad normal nula y añade la tensión de deslizamiento. La pared puede tener cualquier dirección (2D y 3D): la ley actúa sobre la velocidad tangencial con la normal de cada cara, y la velocidad normal se anula atando las componentes en los nodos.
- El problema pasa a ser no lineal si la ley lo es: usar siempre `ProblemType.nonlinear`.

### Ecuación de estado

```python
from Source.Physics.Rheology import TaitPVT

TAIT = TaitPVT(b1m=1.006e-3, b2m=4.936e-7, b3m=7.989e7, b4m=3.53e-3,
               b1s=9.073e-4, b2s=1.49e-7, b3s=2.601e8, b4s=2.353e-3,
               b5=453.9, b6=1.709e-7, b7=1.009e-4, b8=4.788e-2, b9=1.553e-8)
flow.setDensityLaw(TAIT, T=T_MELT, ambient=1e5)     # flujo compresible: Taylor-Hood
```

`setDensityLaw` está en `ff` ([flujo de fluidos](flujo_fluidos.md)). El método `density(p, T)` de `TaitPVT` es el que usa el flujo.

## 3. Condiciones de contorno

### Pared con deslizamiento (`addBC_SlipLawEdges`)

Sobre la pared $\Gamma_s$, con normal $n$ y tangente $t$, velocidad de deslizamiento $u_s = u\cdot t$:

$$u\cdot n = 0,$$

$$\text{tracción tangencial que la pared ejerce sobre el fluido} = -\tau(u_s)\,t,$$

donde $\tau(u_s)$ es la ley elegida. En la formulación débil se añade al residuo de cantidad de movimiento el término

$$\int_{\Gamma_s} \tau(u_s)\, v\cdot t \; d\Gamma,$$

con $v$ la función de prueba. Por construcción, $\tau$ tiene el signo de $u_s$ y se opone al deslizamiento.

Leyes disponibles:

- **Navier** (`NavierSlip(beta)`): $\tau(u_s) = \beta\, u_s$. $\beta$ [Pa·s/m] es el coeficiente de fricción. La longitud de extrapolación es $\mu/\beta$.
- **Ley de potencia** (`PowerSlip(k, m, tau_c, u_c, u_min)`): $\tau(u_s) = k\,|u_s|^{m-1}\,u_s + \tau_c\,(1 - e^{-|u_s|/u_c})\,\mathrm{sign}(u_s)$. El término $\tau_c$ es un umbral: por debajo de él la pared "se pega". $u_{\min}$ regulariza la potencia en $u_s = 0$, donde es singular para $m < 1$, y por debajo de $u_{\min}$ la ley es lineal.

### Sin condiciones especiales

Las leyes de viscosidad no imponen condiciones de contorno. Actúan dentro del dominio, en la tensión viscosa $2\mu\varepsilon(u)$ de [flujo de fluidos](flujo_fluidos.md). El contorno es el de la física que las usa.

La ley de Tait no tiene condiciones de contorno propias: el campo de presión y el de temperatura son los de la física de flujo y de calor.

## 4. Salidas

- `law.viscosity(gamma_dot, T=0.0)`: $\mu$ para un array de velocidades de deformación (y temperaturas), fuera del modelo.
- Campo derivado `viscosity` de la física de flujo (`ff.derived_fields`): $\mu$ proyectado sobre la malla, con la ley activa.
- `TaitPVT.specific_volume(p, T)` [m³/kg], `density(p, T)` [kg/m³], `expansion(p, T)` [1/K] y `transition(p)` [°C] (temperatura de transición).
- `Fit` de [Fitting](fitting.md) (cuando exista su documento): el modelo ajustado es un objeto de este módulo.

## 5. Ejemplos

Cross, en una cápsula capilar (`Example_Capillary_Rheometer.py`):

```python
from Source.Physics.Rheology import Cross
melt = Cross(mu0=945.0, tau_star=2.5e4, n=0.28)     # fundido tipo PP a 230 °C (ilustrativo)
fluid.setViscosityLaw(melt)
```

Cross-WLF con temperatura, en una rendija no isoterma (`Example_Polymer_Slit_Die.py`, `Example_Filling_NonIsothermal.py`):

```python
melt = CrossWLF(n=0.28, tau_star=2.5e4, D1=5.0e13, D2=263.15, A1=30.0, A2=51.6)
fluid.setViscosityLaw(melt)
```

Empaque compresible con Tait (`Example_Packing.py`):

```python
flow.setViscosityLaw(Cross(mu0, VISCOSITY.tau_star, VISCOSITY.n, gamma_min=1e-2))
flow.setDensityLaw(TAIT, T=T_MELT, ambient=1e5)
```

Viscosidad newtoniana con desplazamiento de Arrhenius (`Example_Viscoelastic_NonIsothermal.py`):

```python
flow.setViscosityLaw(Arrhenius(Newtonian(SOLVENT), E_R, T_REF))
polymer.setTemperatureShift(arrhenius_shift(E_R, T_REF))
```

Pared deslizante con ley de potencia (`Test/test_slip_ptt.py`, `test_power_slip`).

## 6. Validación

Tests (desde la raíz del proyecto, con `.venv/Scripts/python.exe -m pytest <archivo> -v`):

- `Test/test_non_newtonian.py`: `test_viscosity_laws` (las leyes frente a sus formas cerradas: límites de baja y alta cizalla, rama de ley de potencia, tensión de Bingham por encima del umbral), `test_power_law_channel` (canal con ley de potencia), `test_bingham_channel_has_a_plug` (tapón de Bingham), `test_viscous_heating_in_couette_flow` y `test_temperature_dependent_viscosity_in_couette_flow` (Couette con calor y con viscosidad dependiente de T), `test_coupled_tangent_against_finite_differences` (tangente del acoplamiento).
- `Test/test_slip_ptt.py`: `test_navier_slip_is_exact`, `test_power_slip`, `test_slip_threshold`, `test_slip_tangent` (tangente del deslizamiento frente a diferencias finitas) y `test_viscoelastic_channel_with_slip`.
- `Test/test_compressible.py`: `test_tait_reduces_to_its_branches` (Tait frente a sus dos ramas), `test_tait_fit_recovers_its_parameters` (recuperación de parámetros), `test_steady_channel_against_lubrication` (canal compresible frente a lubricación) y `test_packing_against_the_pressure_diffusion`.

No se han ejecutado en esta documentación: las afirmaciones se han contrastado con el código y los docstrings.

## 7. Limitaciones

- **Las leyes deben ser compatibles con `jax.numpy`.** Se derivan automáticamente para la tangente de Newton. Una función escrita con `numpy` puro no vale.
- **Regularizaciones.** Las leyes de potencia y de Herschel-Bulkley tienen un $\dot\gamma_{\min}$ por defecto de $10^{-3}$ s⁻¹; Cross y CrossWLF tienen $0$ por defecto. Un valor distinto cambia la viscosidad a baja cizalla, donde un fundido que se para (empaque, extremo cerrado) puede dar una tangente no acotada. Ver el docstring de `Cross`. `CrossWLF.gamma_min_for(tol, T)` da el $\dot\gamma_{\min}$ que cambia la viscosidad en reposo en la fracción `tol` a la temperatura más fría del flujo: $\dot\gamma_{\min} = (\tau^*/\mu_0)\,(\text{tol}/(1-\text{tol}))^{1/(1-n)}$. Para el PS 158N a 180 °C, 1 % pide $1.1\times10^{-3}$ s⁻¹ y vuelve finita una derivada que sin él es 4700 veces mayor. El valor por defecto sigue siendo 0 (la ley tal como está escrita).
- **CrossWLF válida por encima de $T^*$**, aproximadamente la transición vítrea. Fuera de ese rango el resultado es una extrapolación. `CrossWLF.viscosity(gamma_dot, T)` avisa (`UserWarning`) cuando $T < T^* = D_2 + D_3 p$.
- **Presión en CrossWLF con $D_3$.** La presión que lee es la del campo `p`, con su nivel absoluto: usar la presión real a la salida, no la manométrica. Es la misma convención que `setDensityLaw`. `setViscosityLaw` lo avisa explícitamente al recibir una ley con $D_3 
e 0$.
- **Tait y cristalización.** El salto de volumen en la transición se suaviza con `width` [K] para que Newton pueda derivarlo. En el Tait suelto no hay calor latente, y por eso `expansion()` no incluye el salto (ver el docstring de `TaitPVT.expansion`). El volumen y el calor ya comparten la misma cristalinidad $X$ donde hay cristalización: `HeleShawFilling.setCrystallization(kinetics, latent, pvt=tait)` (densidad por `density_crystallinity`, calor $\rho L\,dX/dt$) y `WallThermal(kinetics, latent)` en el soplado. En la física general (`ff` con `ht`) no hay campo de cristalinidad: es una física nueva, que se deja hasta que un caso 2D/3D de empaque la pida.
- **Deslizamiento en paredes oblicuas.** Hecho (`Test/test_oblique_walls.py`): canal inclinado a 30° y 51.6° exacto a 1e-14 con Taylor–Hood, ley de potencia a 1e-9, y 3D (hex8 y hex27) a 1e-14. En una pared curva la restricción $u\cdot n = 0$ usa la normal promediada en el nodo (aproximada, converge con la malla). Una salida desarrollada oblicua solo en 2D.
- **Convergencia desde reposo.** Medido con Cross-WLF realista (PS 158N, 180 y 230 °C, presión impuesta de $10^3$ a $10^7$): Newton converge en 3 a 18 iteraciones. Solo el adelgazamiento extremo ($n \le 0.15$ sobre decenas de décadas de cizalla) es lento o no converge (ley de potencia con $n = 0.15$: 31 iteraciones; con $n = 0.1$ no converge). Arrancar desde una solución newtoniana no ayuda (32 a 47 iteraciones, frente a 31 desde reposo) y la globalización pseudo-transitoria es peor en esos casos: no se implementó un arranque automático.
