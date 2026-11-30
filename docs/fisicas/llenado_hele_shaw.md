# Llenado de molde en aproximación Hele-Shaw (`HeleShawFilling`)

**Archivo fuente:** `Source/Physics/HeleShaw.py`
**Clases:** `HeleShawFilling` (llenado, presión y temperatura) y `GapFluidity` (fluidez del espesor)
**Campos:** presión `p` en la malla plana, fracción llenada `f` por nodo, temperatura `T(z)` por celda a través del espesor
**Forma de uso:** objeto propio, **no** es una subclase de `physics`: no se combina con `Model(psc=...)`.

> Esta física se usa directamente desde su propio objeto (`HeleShawFilling(...).fill()`), no con `Model.solve()`.

---

## 1. Qué resuelve a nivel físico

Describe el **llenado de una cavidad delgada** (una pieza de inyección o de molde de espesor pequeño frente a sus otras
dimensiones) con un polímero fundido. Se usa la aproximación de **Hele-Shaw** (lubricación): el flujo es casi
bidimensional en el plano de la pieza, y el espesor local $h(x, y)$ solo entra como coeficiente.

El fundido llena la cavidad desde una o varias entradas (*gates*). Por cada punto del plano, el caudal por unidad de
ancho es

$$
\mathbf{q} = -S\,\nabla p,
\qquad
S = \int_{-b}^{b} \frac{z^2}{\eta(\dot\gamma(z))}\,dz = 2\int_0^b \frac{z^2}{\eta(\dot\gamma(z))}\,dz,
\qquad b = \frac{h}{2}
$$

donde $z$ es la coordenada a través del espesor (con origen en el plano medio), $\eta$ la viscosidad y $\dot\gamma(z)$ la
velocidad de deformación local. La **fluidez** $S$ depende de $|\nabla p|$ porque la viscosidad no newtoniana cambia con el
corte.

Para un fluido newtoniano se recupera la ley clásica: $S = \dfrac{2b^3}{3\eta} = \dfrac{h^3}{12\eta}$, es decir,
$\mathbf{q} = -\dfrac{h^3}{12\eta}\nabla p$.

Relación entre corte y gradiente, que determina $\dot\gamma(z)$:

$$
\dot\gamma(z)\,\eta\big(\dot\gamma(z)\big) = z\,|\nabla p|
$$

El esfuerzo crece linealmente desde el plano medio ($z = 0$) hasta la pared ($z = b$).

### 1.1 Ecuaciones que se resuelven

**Conservación de masa en el fundido** (con $\partial_t(h f)$ en la zona llena):

$$
\partial_t\!\left(\int_\text{celda} h f\,dA\right) + \oint \mathbf{q}\cdot\mathbf{n}\,d\Gamma = 0
$$

**Presión** (combinando con la ley de flujo, en la zona llena):

$$
\nabla\cdot\big(S(|\nabla p|)\,\nabla p\big) = 0
$$

con las condiciones de entrada y del frente descritas en la sección 3.

**Frente de llenado** (método de volúmenes de control con factor de llenado, FAN): cada nodo $i$ posee el volumen
$V_i = \int N_i\,h\,dA$ y se llena hasta un factor $f_i \in [0, 1]$:

$$
V_i\,\frac{df_i}{dt} = R_i
$$

donde $R_i$ es el caudal que recibe el nodo (la reacción del sistema en ese nodo). Cada paso de tiempo dura hasta que
llena el siguiente nodo. La masa se conserva exactamente, porque las reacciones suman el caudal inyectado.

### 1.2 Temperatura (opcional, `setThermal`)

Con temperatura, cada nodo lleva un perfil $T(z)$ en celdas finitas a través de la mitad del espesor. Cada paso se
separa en:

- **Convección en el plano**, implícita y conservativa: el intercambio entre nodos es el flujo de los elementos finitos,
  repartido entre las celdas según el perfil de velocidades $u(z)$.
- **Conducción a través del espesor con calentamiento viscoso**:

$$
\rho C_p\,\frac{\partial T}{\partial t} = k\,\frac{\partial^2 T}{\partial z^2} + \eta\,\dot\gamma^2
$$

  con el calor de disipación $\eta\dot\gamma^2 = z\,|\nabla p|\,\dot\gamma$, resuelto implícitamente por nodo (sistema tridiagonal).

La viscosidad depende entonces de la temperatura de cada celda: $\eta = \eta(\dot\gamma, T(z))$.

**Capa congelada:** las celdas por debajo de la temperatura de no flujo `T_noflow` no fluyen ni se calientan. La capa
congelada estrecha el canal efectivo.

---

## 2. Cómo se configura

### 2.1 Malla y espesor

La malla es el **planform** de la pieza (2D, elementos lineales T3 o Q4). El espesor se da en metros, como número o
como función:

```python
from Source.Pre_processing.Mesh import Mesh
from Source.Physics.HeleShaw import HeleShawFilling

fill = HeleShawFilling(mesh, gap=2e-3, viscosity=law)            # espesor completo h = 2 mm
fill = HeleShawFilling(mesh, gap=lambda x, y: h(x, y), viscosity=law)
```

- Los elementos cuadráticos no se admiten: los volúmenes de control necesitan pesos positivos.
- En isotermo, el número de espesores distintos debe ser de **200 como máximo** (tabla de fluidez; ver sección 7).

### 2.2 Ley de viscosidad

Dos formas:

```python
# 1) función de la velocidad de deformación al cuadrado, eta(gamma_dot^2), isoterma
fill = HeleShawFilling(mesh, gap=h, viscosity=lambda g2: mu + 0 * g2)

# 2) ley de Source.Physics.Rheology a una temperatura fija T
fill = HeleShawFilling(mesh, gap=h, viscosity=CrossWLF(...), T=230.0)
```

- En la función, el argumento es $\dot\gamma^2$, no $\dot\gamma$ (igual que en el resto de `Rheology`).
- Con temperatura (`setThermal`), la ley debe depender de $T$: una ley de `Rheology` (p. ej. `CrossWLF`) o una función
  $\eta(\dot\gamma^2, T)$ escrita con `jax.numpy`.

### 2.3 Entrada (gate)

```python
gate = mesh.boundary_edges(lambda x, y: x < 1e-9 and abs(y - Ly / 2) < 0.005)
fill.addGate(gate, Q)          # caudal total Q [m³/s], repartido por longitud sobre las aristas
```

- El caudal se reparte uniformemente sobre las aristas (por unidad de longitud).
- Los nodos de la entrada empiezan llenos.
- Se pueden añadir varias entradas.

### 2.4 Llenado inicial (short shot)

```python
fill.setFilled(lambda x, y: (x - x0) ** 2 + (y - y0) ** 2 < r ** 2)   # nodos llenos al inicio
```

### 2.5 Temperatura

```python
fill.setThermal(T_melt=230.0, T_mold=50.0, rho=970.0, cp=2000.0, k=0.22,
                htc=5000.0, T_noflow=180.0, cells=20, viscous_heating=True)
```

| Parámetro | Significado | Unidades |
|---|---|---|
| `T_melt` | Temperatura de entrada del fundido | °C |
| `T_mold` | Temperatura del molde | °C |
| `rho`, `cp`, `k` | Densidad, calor específico y conductividad del fundido (constantes) | kg/m³, J/(kg·K), W/(m·K) |
| `htc` | Coeficiente de transferencia con el molde (ver sección 3.4). `None`: pared a `T_mold`; `0`: adiabática | W/(m²·K) |
| `T_noflow` | Temperatura de no flujo: celdas más frías quedan congeladas | °C |
| `smooth_freeze` | `True`: la capa congelada se cuenta por la fracción de cada celda por debajo de `T_noflow` (temperatura lineal entre centros, extrapolada a la pared) y no por celdas enteras; por defecto `False` | |
| `cp`, `k` | Números o funciones de la temperatura (°C, `numpy`): $c_p(T)$ y $k(T)$ del fundido en la conducción a través del espesor y en la energía de la cavidad | J/(kg K), W/(m K) |
| `cells` | Número de celdas uniformes entre el plano medio y la pared, o bordes en (0, 1) (`edges=`) | — |
| `viscous_heating` | Incluye el calentamiento viscoso | bool |

### 2.6 Ejecución

```python
history = fill.fill(t_end=10.0, progress=True, every=50)
```

- Avanza nodo a nodo hasta `t_end` o hasta que todos los nodos estén llenos.
- Devuelve `history`, una lista de tuplas `(t, volumen fundido, presión media en la entrada, iteraciones de Newton,
  nodos llenos)`.
- `on_step(fill)` se llama tras cada paso (útil para animaciones).

---

## 3. Condiciones de contorno

El problema es de presión con condiciones de frontera mixtas. Las condiciones se aplican sobre el planform.

### 3.1 Entrada con caudal impuesto (gate)

$$
S\,\nabla p\cdot\mathbf{n} = g = \frac{Q}{L_\text{gate}} \quad \text{en } \Gamma_\text{gate}
$$

con $\mathbf{n}$ saliente y $L_\text{gate}$ la longitud total de la entrada. Como $\mathbf{q}\cdot\mathbf{n} = -S\nabla p\cdot\mathbf{n} = -g$,
el caudal entra al dominio ($Q > 0$ entrante). Es una condición natural de Neumann: en la forma débil aporta
$\int_{\Gamma_\text{gate}} g\,N_i\,d\Gamma$ al término fuente.

### 3.2 Frente libre con venteo (presión nula)

$$
p = 0 \quad \text{en los nodos no llenos que tocan el fundido}
$$

El aire sale libremente por el frente: la presión es nula ahí. El caudal que recibe cada uno de esos nodos es su reacción
$R_i$, que avanza su factor de llenado (sección 1.1).

### 3.3 Paredes del molde

$$
\mathbf{q}\cdot\mathbf{n} = 0 \quad \text{en las paredes sin entrada}
$$

Es la condición natural: no hay caudal a través de la pared. No hay que escribir nada.

### 3.4 Térmica: pared y plano medio

Con `setThermal`, a través del espesor $z \in [0, b]$:

- **Plano medio** ($z = 0$, por simetría): $\partial T/\partial z = 0$.
- **Pared** ($z = b$), con coeficiente $h_\text{tc}$:

$$
-k\,\frac{\partial T}{\partial z} = h_\text{tc}\,(T - T_\text{mold}) \quad \text{en } z = b
$$

  - `htc = None`: la cara de la pared se fija a $T = T_\text{mold}$ (Dirichlet, con la mitad de la celda como distancia).
  - `htc = 0`: pared adiabática, $\partial T/\partial z = 0$.

- **Entrada**: el fundido que entra llega a $T = T_\text{melt}$ en las celdas que reciben caudal.

### 3.5 Frente térmico: celdas congeladas

Una celda con $T < T_\text{noflow}$ no tiene flujo ni calentamiento. Su viscosidad se evalúa en $T_\text{noflow}$, pero no
contribuye a $S$ ni al calor. Si el frente se congela y corta la entrada, el llenado termina en **tiro corto**
(`fill.short_shot`).

---

## 4. Salidas útiles

| Atributo o método | Qué devuelve |
|---|---|
| `fill.p` | Presión nodal (Pa) |
| `fill.fill_factor` | Factor de llenado $f_i \in [0,1]$ por nodo |
| `fill.fill_time` | Instante en que cada nodo llenó: las **isócronas** del llenado |
| `fill.melt_volume()` | Volumen de fundido (m³) |
| `fill.S` | Fluidez por elemento, $S$ [m³/(Pa·s)] |
| `fill.T` | Temperatura de cada celda a través del espesor, por nodo |
| `fill.mean_temperature()` | Temperatura media a través del espesor, por nodo |
| `fill.frozen_fraction()` | Fracción del espesor por debajo de `T_noflow`, por nodo |
| `fill.short_shot` | Instante del tiro corto, o `None` |
| `history` | Serie temporal de volumen, presión de entrada, iteraciones de Newton y nodos llenos |

Presión de entrada: $p_\text{gate} = \overline{p}$ en los nodos de la entrada (`history[-1][2]`).

---

## 5. Ejemplos de uso

### 5.1 Tira con caudal constante (test, con solución exacta)

Caudal $Q$ constante por unidad de ancho en una tira de espesor $h$ y longitud llenada $L(t)$. Con fluido newtoniano,
$\Delta p = \dfrac{12\,\mu\,Q\,L}{h^3\,W}$ entre la entrada y el frente. El test comprueba que el volumen crece como $Qt$
(masa exacta) y que la presión de entrada se acerca a la exacta con error de primer orden.

### 5.2 Disco centrado (`Test/test_hele_shaw.py::test_centre_gated_disk`)

Entrada en el centro de un disco de radio $R$ con $r_0$ radio de la entrada. Para un fluido newtoniano, la presión en la
entrada, cuando el frente está en $r_f$, es

$$
p_\text{gate} = \frac{6\,\mu\,Q}{\pi h^3}\,\ln\frac{r_f}{r_0}
$$

El test comprueba esta presión con un error menor del 0.5 %, y la posición del frente dentro de un volumen de control.

### 5.3 Llenado no isotermo de una placa con inserto (`Example_Filling_NonIsothermal.py`)

```python
fill = HeleShawFilling(mesh, h, LAW, T=T_MELT)
fill.setThermal(T_MELT, T_MOLD, RHO, CP, K, htc=HTC, T_noflow=T_NOFLOW, cells=20)
fill.addGate(gate, volume / fill_time)
fill.fill(progress=True, every=400)
print(fill.short_shot, fill.frozen_fraction().mean())
```

Usa `CrossWLF` para el polímero, un espesor de 2 mm, molde a 50 °C y entrada a 230 °C. Es un archivo no rastreado por git
(ver sección 7).

### 5.4 Caso manual con gmsh (`Test/manual/hele_shaw_disk.py`)

Disco centrado con ley newtoniana o de ley de potencia, para explorar con un mallado generado por gmsh.

---

## 6. Validación

| Caso | Dónde | Qué comprueba |
|---|---|---|
| Fluidez de la ley de potencia | `Test/test_hele_shaw.py::test_gap_fluidity` | $S$ frente a la integral directa |
| Tira con caudal constante | `Test/test_hele_shaw.py::test_strip` | Masa exacta; presión de entrada frente a la exacta con error de primer orden |
| Disco con entrada central | `Test/test_hele_shaw.py::test_centre_gated_disk` | Presión $6\mu Q/(\pi h^3)\ln(r_f/r_0)$ con error menor del 0.5 %; frente dentro de un volumen de control |
| Núcleo térmico (kernel) | `Test/test_hele_shaw_thermal.py::test_fluidity_kernel` | Coincidencia con `GapFluidity` isoterma (1e-6); $S = 2z_f^3/(3\mu)$ con capa congelada |
| Enfriamiento de una losa | `Test/test_hele_shaw_thermal.py::test_slab_cooling` | Solución en serie de una losa en reposo |
| Graetz | `Test/test_hele_shaw_thermal.py::test_graetz` | Marcha independiente con scipy a 0.5, 1 y 2 longitudes de Graetz |
| Balance de energía adiabático | `Test/test_hele_shaw_thermal.py::test_energy_adiabatic` | Calor = trabajo de la entrada $\int p\,F\,dt$ a precisión de redondeo |
| Límite isotermo | `Test/test_hele_shaw_thermal.py::test_isothermal_limit` | Con temperatura uniforme se recupera el caso isotermo |
| Tiro corto | `Test/test_hele_shaw_thermal.py::test_short_shot` | Detección del tiro corto por congelación |

Ejecución (desde la raíz del proyecto):

```bash
.venv/Scripts/python.exe -u Test/test_hele_shaw.py
.venv/Scripts/python.exe -u Test/test_hele_shaw_thermal.py
```

---

## 7. Limitaciones y puntos a revisar

- **No es un `physics`:** no admite `Model(psc=...)`, `setVelocity` ni `solverConfiguration`. Su bucle de llenado es propio.
- **Elementos lineales solamente** (T3, Q4).
- **Espesor:** sin temperatura, la fluidez se interpola en una tabla por espesor, y `solve_pressure` lanza error si hay
  más de 200 espesores distintos (redondeados). Con temperatura no se usa esa tabla: la fluidez se calcula por elemento.
- **Fluidez por elemento:** $S$ se evalúa con el módulo medio de $\nabla p$ del elemento (aproximación de un punto por
  elemento). Por eso el frente se conoce con un volumen de control de precisión.
- **Sin axisimétrico:** solo en el plano.
- **Frente conocido a un volumen de control:** la posición del frente tiene la resolución de la malla; no es un frente
  Con `fill(batch=...)` varios nodos del frente se llenan por paso: contra el llenado nodo a nodo, los tiempos de llenado quedan a 0.37 % del tiempo de llenado (rms), la
  presión de entrada a 0.2 % y los pasos bajan 4.6 veces (disco con entrada central, lote 0.2).
- **Capa congelada por celda o por fracción.** Cortada por celdas enteras (por defecto), la fluidez $S$ da un salto cada vez que una celda cruza `T_noflow`: con 12 celdas en el
  medio espesor, la presión máxima de una placa baja en escalones de 1.2 % e incluso sube (rugosidad de 4.6 % al barrer la temperatura del molde), y frente a una losa con
  solución exacta el error de $S$ llega a 37 % con 12 celdas (21 % con 24, 10 % con 48). Ese era el "ruido de 2 % de ciclo a ciclo de la presión máxima" que se atribuía a los lotes
  del frente; **los lotes no tienen que ver** (la presión es la misma con `batch` 0, 0.1 y 0.5). Con `smooth_freeze=True` la presión cae linealmente (−0.15 % por kelvin, rugosidad de 0.001 %),
  y el error de $S$ frente a la losa es de 5.5 %, 1.3 % y 0.35 % con 12, 24 y 48 celdas (segundo orden). Los ciclos de molde de `Test/test_cycle.py` lo usan: la presión máxima baja de forma
  monótona y lisa a 0.5 %. El valor por defecto sigue siendo el corte por celda porque cambia los números de las pruebas térmicas existentes.
- **$c_p$ y $k$ de la temperatura.** Retrasados un paso (se evalúan con la temperatura al inicio de la conducción: primer orden en el paso) y con la media armónica de $k$ entre celdas. Contra el método de líneas
  de la misma ecuación (400 celdas, `solve_ivp`): con 24 celdas y paso 0.00625 s, error máximo de 0.25 K sobre un salto de 190 K, y la energía de la cavidad (integral de $\rho c_p$) a 4e-4 de la entalpía exacta.
  La convección en el plano mezcla temperaturas, lo que conserva la energía solo con $c_p$ constante, y los canales de alimentación (`addRunners`) conservan los valores a `T_melt`. Falta $c_p$ con la cristalinidad $X$.
  sub-celda.
- **Frente de aire:** el aire se supone que sale libremente (venteo), sin cálculo de la presión del aire ni de las
  burbujas.
- **Tiro corto:** `solve_pressure` lanza `RuntimeError` si la presión no tiene solución; `fill` corta con `short_shot`
  solo cuando hay temperatura. En isotermo, si ningún nodo recibe fundido, se lanza un error.
