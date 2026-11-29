# Ajuste de parámetros reológicos (`Fitting`)

Fuente: `Source/Physics/Fitting.py`. Es una herramienta de preproceso: toma datos medidos y devuelve los parámetros de las leyes de [reología](reologia.md) (`CrossWLF`, `TaitPVT`) y de la viscoelasticidad (espectro de Maxwell y parámetro no lineal de Giesekus o PTT). No interviene en la resolución del modelo: sus resultados se copian en `setViscosityLaw`, `setDensityLaw` o `setModes`.

## 1. Qué resuelve

Los modelos de [viscoelasticidad](viscoelasticidad.md) y de [flujo de fluidos](flujo_fluidos.md) necesitan parámetros que vienen de medidas de reómetro, no de un catálogo. `Fitting` ajusta esos parámetros por mínimos cuadrados, a partir de cinco tipos de datos:

| Dato medido | Función | Resultado |
|---|---|---|
| Viscosidad $\eta(\dot\gamma, T)$ a varias temperaturas | `fit_cross_wlf` | `CrossWLF` |
| Barridos de frecuencia $G'$, $G''$ a varias temperaturas | `shift_factors`, `fit_wlf`, `fit_arrhenius` | $a_T$, $C_1$, $C_2$ o $E_R$ |
| Espectro en la curva maestra | `fit_spectrum` | modos $(\mu_i, \lambda_i)$ |
| Viscosidad en cizalla del espectro | `fit_nonlinear_parameter` | $\alpha$ (Giesekus) o $\varepsilon$ (PTT) |
| pvT: $v(p, T)$ | `fit_tait` | `TaitPVT` |

Y dos funciones auxiliares: `cross_wlf_from_wlf` (la ley Cross-WLF a partir de un desplazamiento WLF) y `maxwell_moduli` (módulos de un espectro, para generar datos o comprobar un ajuste).

Todos los ajustes trabajan con **errores relativos**: se minimizan los logaritmos de los datos. Los datos reológicos abarcan décadas, y su dispersión es de un porcentaje.

## 2. Cómo se configura

Ejemplo mínimo con datos propios de viscosidad:

```python
from Source.Physics.Fitting import fit_cross_wlf

fit = fit_cross_wlf(gamma_dot, T, eta)     # arrays: 1/s, °C, Pa s
print(fit)                                  # parámetros, desviación estándar, error rms
flow.setViscosityLaw(fit.model)             # el modelo ajustado es una CrossWLF
```

Convenciones comunes a todas las funciones:

- **Temperaturas en °C**, como en el resto del código. Las funciones que necesitan Kelvin lo convierten internamente.
- **Presiones en Pa.** En `fit_tait` deben ser absolutas. En `fit_cross_wlf`, solo se usan si se ajusta $D_3$.
- **Tasas y frecuencias positivas.** Si hay valores $\le 0$, la función lanza `ValueError`.
- **Valor devuelto `Fit`.** Un objeto con tres campos:
  - `params`: diccionario con los parámetros ajustados.
  - `std`: desviación estándar de cada parámetro, estimada por linealización.
  - `rms`: raíz cuadrada del valor medio de los residuos (en logaritmo natural, así que se lee como error relativo).
  - `model`: la ley o el espectro ajustado, listo para usar en el modelo.

Flujo completo de trabajo, como en `Example_Fit_Rheology.py`:

```bash
.venv/Scripts/python.exe Example_Fit_Rheology.py viscosidad.csv oscilatorio.csv [T_ref]
```

Sin archivos, el ejemplo usa datos **sintéticos** de un material conocido, con un 3 % de dispersión, para mostrar el proceso. Los CSV deben tener encabezado:

- `viscosidad.csv`: columnas `T`, `gamma_dot`, `eta`.
- `oscilatorio.csv`: columnas `T`, `omega`, `Gp`, `Gpp`.

El ejemplo sigue cuatro pasos:

1. Curva maestra: factores $a_T$ de los barridos, y su ajuste WLF ($C_1$, $C_2$).
2. Espectro de Maxwell en $T_{\text{ref}}$ sobre la curva maestra.
3. Parámetro $\alpha$ de Giesekus a partir de la viscosidad en $T_{\text{ref}}$, dentro de la ventana del espectro.
4. Cross-WLF a todas las temperaturas.

Al final imprime las líneas para usar los resultados:

```python
flow.setViscosityLaw(CrossWLF(n=..., tau_star=..., D1=..., D2=..., A1=..., A2=...))
polymer.setModes([(mu, lam, alpha), ...])
```

## 3. Condiciones de contorno

No aplica: `Fitting` no resuelve ecuaciones de campo. Las ecuaciones que ajusta son las de los modelos de cada documento de física. Las principales:

**Cross-WLF** (sobre $\ln\eta$):

$$\ln\eta_{\text{mod}}(\dot\gamma, T) = \ln\mu_0(T) - \ln\!\left(1 + \left(\frac{\mu_0(T)\,\dot\gamma}{\tau^*}\right)^{1-n}\right),\qquad \mu_0(T) = D_1 \exp\!\left(-\frac{A_1 (T - D_2 - D_3 p)}{A_2 + T - D_2}\right)$$

con $T$ y $D_2$ en Kelvin. Los parámetros $\tau^*$ y $D_1$ se ajustan por su logaritmo.

**Desplazamiento WLF** (sobre $\log_{10} a_T$):

$$\log_{10} a_T = -\frac{C_1 (T - T_{\text{ref}})}{C_2 + T - T_{\text{ref}}}$$

**Arrhenius** (sobre $\ln a_T$):

$$\ln a_T = E_R\left(\frac{1}{T} - \frac{1}{T_{\text{ref}}}\right),\qquad T \text{ en K}$$

**Espectro de Maxwell** (sobre los módulos, con $x_i = \omega\lambda_i$ y $G_i = \mu_i/\lambda_i$):

$$G'(\omega) = \sum_i G_i \frac{x_i^2}{1 + x_i^2},\qquad G''(\omega) = \sum_i G_i \frac{x_i}{1 + x_i^2}$$

**Parámetro no lineal** (Giesekus o PTT): la viscosidad en cizalla $\eta(\dot\gamma)$ del modelo de [viscoelasticidad](viscoelasticidad.md) con el espectro ya ajustado, con $\alpha$ o $\varepsilon$ como única incógnita.

**Tait pvT** (sobre $v/v_{\text{medido}}$): la ecuación de dos dominios de [reología](reologia.md), con las 13 constantes $b_1$ a $b_9$ y $C$ fija a 0.0894.

## 4. Salidas

Cada función devuelve un `Fit` (sección 2). Además:

- `fit_spectrum` deja en `params` los módulos `G0`, `G1`, ..., los tiempos `lam0`, `lam1`, ... y `eta0`, la viscosidad a cizalla nula ($\sum_i G_i \lambda_i$). `model` es la lista de modos `[(mu_i, lam_i, 0.0)]`, lista para `ve.setModes`.
- `fit_nonlinear_parameter` devuelve `model` con el mismo espectro y el parámetro ya puesto en la tercera columna de cada modo.
- `fit_tait` añade a `params` tres errores por zona: `rms_melt` (fundido), `rms_solid` (sólido) y `rms_transition` (zona de transición), y `max_error`.
- `shift_factors` devuelve una lista de $a_T$ en el mismo orden que las temperaturas dadas.
- `cross_wlf_from_wlf` devuelve una `CrossWLF` sin ajuste: $D_1 = \mu_{0,\text{ref}}$, $D_2 = T_{\text{ref}}$ (K), $A_1 = C_1 \ln 10$, $A_2 = C_2$.

## 5. Ejemplos

Cross-WLF desde la viscosidad, con $A_2$ fija (valor por defecto):

```python
fit = fit_cross_wlf(gamma_dot, T, eta)                       # free: n, tau_star, D1, D2, A1
fit = fit_cross_wlf(gamma_dot, T, eta, free=('n', 'tau_star', 'D1'),
                    fixed={'D2': 263.15, 'A1': 30.0})          # fijando D2 y A1
```

Desplazamiento WLF desde barridos de frecuencia:

```python
aT = shift_factors(temps, omegas, Gps, Gpps, T_ref=220.0)   # T_ref debe ser una de las temperaturas
wlf = fit_wlf(temps, aT, 220.0)
print(wlf.params['C1'], wlf.params['C2'])
```

Espectro y parámetro de Giesekus:

```python
spectrum = fit_spectrum(omega_master, Gp_master, Gpp_master)     # dos tiempos por decada (per_decade=2), una decada de margen
alpha = fit_nonlinear_parameter(spectrum.model, gamma_dot_ref, eta_ref, 'giesekus')
```

pvT para el empaque (`Example_Packing.py`):

```python
law = fit_tait(p_pa, T_celsius, v_m3_kg).model              # un TaitPVT con sus constantes ajustadas
flow.setDensityLaw(law, T=T_MELT, ambient=1e5)
```

## 6. Validación

Tests en `Test/test_fitting.py`, todos con datos sintéticos de parámetros conocidos:

- `test_cross_wlf_from_exact_data`: datos exactos, los parámetros se recuperan con error de redondeo.
- `test_cross_wlf_with_noise`: con un 3 % de dispersión, el error rms queda entre 2 % y 4 %, la ley dentro del 5 % de la exacta, y la viscosidad a cizalla nula en las temperaturas medidas dentro del 4 %.
- `test_time_temperature_superposition`: $a_T$ y $C_1$, $C_2$ recuperados, y $E_R$ de Arrhenius exacto.
- `test_cross_wlf_from_a_wlf_shift`: la viscosidad a cizalla nula de la ley construida sigue el desplazamiento WLF exactamente.
- `test_spectrum`: con los tiempos verdaderos, los módulos se recuperan exactos; con ruido del 2 %, el error rms y la viscosidad $\eta_0$ quedan dentro de tolerancia.
- `test_nonlinear_parameter`: $\alpha$ de Giesekus y $\varepsilon$ de PTT (lineal y exponencial), exactos y con ruido.
- `test_whole_chain_on_a_broad_spectrum`: la cadena completa del ejemplo sobre un espectro ancho con ruido.

Ajuste de Tait: `Test/test_compressible.py`, `test_tait_fit_recovers_its_parameters`.

Comando:

```bash
.venv/Scripts/python.exe -m pytest Test/test_fitting.py -v
```

No se han ejecutado en esta documentación; las afirmaciones se han contrastado con el código, los docstrings y los tests.

## 6.1 Datos medidos (hojas de datos de fabricantes)

`Test/test_fitting_datasheets.py` usa las curvas de viscosidad–cizalla de ocho materiales y la tabla pVT de un PP con 30 % de fibra (`Test/data/fichas/*.csv`):

| Material | Puntos, T (°C) | rms del ajuste | Error al predecir una temperatura omitida (peor caso) |
|---|---|---|---|
| Apec 1745 (PC) | 18, 300–340 | 1.9 % | 4.4 % |
| POLYFORT FPP 20 T (PP, talco) | 18, 230–250 | 1.0 % | 1.1 % |
| POLYFORT FPP 30 GFC (PP, fibra) | 18, 230–250 | 0.0 % | 0.5 % |
| Rynite 530 NC010 (PET) | 18, 280–300 | 0.8 % | 2.7 % |
| Styrolution PS 158N/L | 30, 180–280 | 1.3 % | 3.4 % |
| Styrolution PS ECO 168N BC100 | 30, 200–280 | 9.1 % | 25.4 % |
| XANTAR 19 R (PC) | 48, 270–310 | 0.0 % | 1.4 % |
| Zytel HTN 330 NC010 (PPA) | 21, 280–320 | 0.4 % | 7.1 % |

Dos curvas (PP 30 GFC y XANTAR) se ajustan a 0.00 %: la hoja de datos son los valores de una ley Cross-WLF ya ajustada, y se recuperan. La del PS ECO tiene dispersión propia en las cizallas bajas (la viscosidad sube y baja entre puntos vecinos): 9 % es su piso, no un fallo del ajuste, y es la única que no se puede extrapolar en temperatura. `fit_tait` sobre los 560 puntos pVT del PP 30 GFC K1079 da rms de 0.036 % (error máximo 0.43 %, en la transición) y reproduce, a menos del 1 %, las 13 constantes del archivo de material del repositorio.

## 7. Limitaciones

- **Desviaciones estándar aproximadas.** Se obtienen por linealización y suponen errores independientes del mismo tamaño: con parámetros correlacionados están subestimadas. `fit_cross_wlf(..., bootstrap=N)` da intervalos que no dependen de la linealización (`fit.interval`, percentiles de $N$ reajustes de la curva ajustada con sus residuos remuestreados) y `eta_band(fit, gamma_dot, T)` los da para la viscosidad, que es lo que importa cuando los parámetros no se separan. Calibración medida: con 3 % de dispersión sintética, la banda del 90 % contiene la curva verdadera en el 92 % de los puntos (es una banda de la curva, no de los puntos individuales).
- **Parámetros mal determinados.** Con tres temperaturas en 20 a 40 K, $D_1$, $D_2$ y $A_1$ por separado no están bien determinados (la desviación de $D_1$ pasa de $10^{17}$); la viscosidad dentro del rango medido sí. `fit.warnings` lo dice: sin ningún dato cerca de la meseta newtoniana ($\eta/\mu_0 < 0.5$ en todos: $\mu_0$ y $\tau^*$ solo se determinan juntos), menos de 60 K de temperatura, o desviación mayor que el valor. Con datos medidos: Rynite y el PP 30 GFC solo tienen la rama de ley de potencia; el PS 158N (100 K) y el Apec 1745 sí alcanzan la meseta. Para estabilizar, fijar $D_2$ cerca de $T_g$ con `fixed={'D2': ...}`.
- **$A_2$ fija por defecto** en 51.6 K, el valor de las bases de datos de moldeo. $D_2$ y $A_2$ están muy correlacionadas.
- **$D_2$ tiene varios mínimos locales.** La función prueba varios puntos de partida. Con `guess` para $D_2$ solo se prueba ese.
- **Extrapolación.** Los espectros y las leyes ajustadas describen la ventana de los datos. Fuera de ella, son una extrapolación. En particular, el espectro no describe tiempos más largos que $1/\omega_{\min}$ (ni la viscosidad más allá de la ventana).
- **Espectro mal planteado.** Con más de unos dos modos por década se ajusta el ruido. Con un modo por década quedan errores del 3 al 10 % cuando los modos del material caen entre los tiempos. `refine=True` mejora el ajuste, pero puede mover el modo más largo y con él la viscosidad a cizalla nula (en el caso del ejemplo, un 9 %).
- **$\alpha$ y $\varepsilon$ se fijan solo con la viscosidad de cizalla.** Datos extensionales los determinarían mejor, y las pérdidas de Bagley dependen de ellos.
- **Tait sin cristalización.** `fit_tait` ajusta la zona de transición con un modelo de salto suavizado. El calor latente no se modela, y el error de la zona de transición (`rms_transition`) se reporta aparte.
