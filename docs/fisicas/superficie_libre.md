# Superficie libre de un extrudado (`FreeSurface`)

Fuente: `Source/Physics/FreeSurface.py`. Es un auxiliar, no una física: no tiene `part_name` ni entra en `psc`. Envuelve un `Model` ya configurado de [flujo de fluidos](flujo_fluidos.md) (o de [viscoelasticidad](viscoelasticidad.md), o no isotérmico) y calcula la forma de la superficie que sale de un dado.

## 1. Qué resuelve

Un fluido que sale de un dado se hincha (efecto Barus o *die swell*): el diámetro o el espesor del extrudado es mayor que el del canal. La forma final depende del flujo, así que la superficie es una incógnita. Su condición física es que **no haya tracción sobre ella**, y que la superficie sea una línea de corriente: el fluido no la atraviesa.

`FreeSurface` resuelve esto con el **método de la línea de corriente de Tanner**. En cada iteración:

1. Resuelve el flujo sobre el dominio actual. La superficie libre es una frontera natural, con tracción nula.
2. Integra la condición cinemática a lo largo de la superficie, desde el borde del dado, para que la superficie se convierta en la línea de corriente que sale del borde.
3. Mueve los nodos situados aguas abajo del borde, en la dirección transversal al flujo, en proporción a la nueva altura, y vuelve a construir la discretización.

Se repite con relajación hasta que la altura deja de cambiar. No necesita nada más: funciona con cualquier fluido del código (newtoniano, generalizado, viscoelástico, no isotermo) y en plano o axisimétrico. No modela tensión superficial ni gravedad.

## 2. Cómo se configura

```python
from Source.core import Model
from Source.Physics.FluidFlow import ff
from Source.Physics.FreeSurface import FreeSurface
from Source.enums import StudyType, ProblemType

model = Model(name='hinchamiento', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=1.0), psc=ff)
flow = model.physics
flow.addBC_VelocityEdges(mesh.boundary_edges('inlet'), lambda x, y: (1.5 * (1 - y ** 2), 0.0))
flow.addBC_NoSlipEdges(mesh.boundary_edges('wall'))
flow.addBC_SymmetryEdges(mesh.boundary_edges('axis'))
flow.addBC_OutletEdges(mesh.boundary_edges('outlet'), 0.0)
model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear)

surface = FreeSurface(model, mesh.boundary_edges('surface'), lip=0.0, along=0, relaxation=1.0)
converged = surface.solve(max_iterations=50, tol=1e-6)
print(surface.swell())                       # B = h(final) / H
```

Parámetros del constructor `FreeSurface(model, edges, lip, along=0, relaxation=1.0)`:

- `model`: el modelo, ya configurado con sus condiciones y su solver. `FreeSurface` lo resuelve con `model.solve()` en cada iteración.
- `edges`: las aristas de la superficie libre (`mesh.boundary_edges('surface')`). Deben empezar rectas, a la altura $t = H$, e incluir sus nodos intermedios: esos nodos definen $h$.
- `lip`: la coordenada $s_0$ del borde del dado, donde empieza la superficie.
- `along`: `0` si el flujo va a lo largo de $x$ (plano); `1` si va a lo largo de $y$ (axisimétrico, con $x = r$, $y = z$).
- `relaxation`: fracción de la actualización de $h$ que se aplica en cada iteración (1 = sin relajación).

Método `solve(max_iterations=50, tol=1e-6, progress=True)`: itera hasta que el mayor cambio de $h$ sea menor que `tol` $\cdot H$. Devuelve `True` si converge, `False` si no. Imprime el avance de cada iteración, salvo que `progress=False`.

Métodos de consulta:

- `height()`: $s$ y $h$ de los nodos de la superficie, ordenados a lo largo del flujo.
- `swell()`: $B = h(\text{final}) / H$.
- `streamline()`: la altura nueva de la línea de corriente y el máximo de $|u\cdot n|/|u|$ sobre la superficie actual. Este último es cero cuando la superficie ya es línea de corriente.
- `history`: lista con, para cada iteración, `(cambio de h / H, hinchamiento, |u·n|/|u| máximo, iteraciones no lineales del flujo, segundos)`.

## 3. Condiciones de contorno

Sobre la superficie libre $\Gamma_f$, con normal $n$ y tangente $t$, la física que se resuelve es:

**Tracción nula** (frontera natural, no se impone):

$$\sigma \cdot n = 0 \quad \text{sobre } \Gamma_f$$

Como no se impone ninguna condición de Dirichlet ni de Neumann, la forma de la superficie es consecuencia del flujo.

**Condición cinemática** (la superficie es línea de corriente), integrada a lo largo de $s$ desde el borde del dado:

$$\frac{dh}{ds} = \frac{u_t}{u_s}, \qquad h(s_0) = H$$

donde $s$ es la coordenada a lo largo del flujo, $t$ la transversal, $u_s = u \cdot e_s$, $u_t = u \cdot e_t$. Se discretiza con la regla del trapecio sobre los nodos de la superficie. En el borde, donde $u = 0$, la pendiente es la del nodo siguiente.

**Actualización de la malla** (no es una ecuación física, es el movimiento de los nodos aguas abajo del borde):

$$t \;\to\; t\,\frac{h_{\text{nuevo}}(s)}{h_{\text{viejo}}(s)}, \qquad s > s_0$$

La superficie toma exactamente la altura nueva en sus nodos.

**Criterio de convergencia:**

$$\max_i |h_{\text{nuevo}, i} - h_{\text{viejo}, i}| < \text{tol}\cdot H$$

**Simetría y entrada**: las condiciones del flujo son las de la física que se use (por ejemplo, perfil parabólico en la entrada, no deslizamiento en el dado, simetría en el eje). `FreeSurface` no las cambia. Ver el ejemplo del dado en la sección 5.

## 4. Salidas

- `surface.swell()`: el hinchamiento $B = h(\text{final})/H$.
- `surface.height()`: $(s, h)$ de la superficie, para dibujarla o compararla.
- `model.sol`: los campos del flujo en la última iteración (la del `solve` final sobre la superficie convergida).
- `surface.history`: convergencia iteración a iteración.
- Para comprobar la calidad del resultado: `flow.flowRate(surface_edges)` frente al caudal de entrada. Un caudal que cruza la superficie debería ser casi nulo. Lo usa el test (`leak`).

## 5. Ejemplos

`Example_Die_Swell.py`: dado plano, semialtura $H = 1$, longitud $10H$, extrudado de $20H$, flujo reptante con perfil parabólico a la entrada. Dos casos:

- **Newtoniano.** $B$ se compara con la referencia de Tanner (2002), $B = 1.190 \pm 0.002$. El ejemplo lo converge en una malla refinada en el borde.
- **Giesekus** ($\alpha = 0.2$, $\beta = 1/9$), con continuación en $Wi = \lambda U / H$. El modelo se construye con `psc=[ff, ve]`, y el número de Weissenberg se sube paso a paso con `polymer.setWeissenberg`, reutilizando la superficie de la iteración anterior. Un poco de elasticidad reduce el hinchamiento, con un mínimo cerca de $Wi = 0.25$, y luego lo aumenta casi linealmente. Sin tabla de referencia: la tendencia es la publicada.

Ejecución:

```bash
.venv/Scripts/python.exe Example_Die_Swell.py [tamano en el borde] [Wi maximo] [paso de Wi]
```

Otros casos en `Test/manual/die_swell.py` (newtoniano en fluencia reptante, plano o axisimétrico) y `Test/manual/die_swell_ve.py` (viscoelástico).

## 6. Validación

`Test/test_free_surface.py`, con malla gruesa para que sea rápido:

- `test_plug_flow_does_not_swell`: un dado sin fricción transporta flujo tapón, que no cambia al salir. La superficie se queda en $H$ con error de redondeo, en plano y en axisimétrico.
- `test_newtonian_swell_on_a_coarse_mesh`: hinchamiento newtoniano en plano (1.190, Tanner 2002) y axisimétrico (1.127, Mitsoulis et al. 2012), dentro del 1 %, con convergencia en menos de 20 iteraciones y un caudal que atraviesa la superficie menor que $3\cdot 10^{-4}$ del caudal total.
- `test_the_surface_must_start_straight_at_the_lip`: una superficie que no empieza en $s_0$ o no empieza recta a $t = H$ se rechaza con `ValueError`.

Comando:

```bash
.venv/Scripts/python.exe -u Test/test_free_surface.py
```

El flag `-u` sirve para ver el avance de cada iteración. No se han ejecutado en esta documentación: las afirmaciones se han contrastado con el código, los docstrings y los tests.

## 7. Limitaciones

- **Sin tensión superficial ni gravedad.** `FreeSurface` es el método estacionario de Tanner: sirve para hinchamiento de extrudados donde estos efectos son pequeños. Cuando importan (una gota, una onda, un frente con tensión superficial) use `MovingFreeSurface` (sección 9), que los tiene, es transitorio y valida contra Rayleigh y la onda gravedad–capilar.
- **Superficie inicialmente recta.** Debe empezar en $s = s_0$ a la altura $t = H$, con todos sus nodos sobre esa recta. El constructor lo comprueba.
- **Malla que se mueve.** Solo se mueven los nodos aguas abajo del borde, en proporción a $h$. Con un hinchamiento grande la malla se deforma, y el método está pensado para hinchamientos moderados.
- **Coste.** Cada iteración resuelve el flujo completo y vuelve a construir la discretización. Para mallas finas o modelos no lineales, `history` permite ver cuánto tarda cada iteración.
- **Relajación.** Con `relaxation` menor que 1 cada paso de la superficie es más corto. Se parte de 1 y, si el flujo no converge sobre la superficie nueva, `solve` se repite (ver el reintento abajo).
- **Reintento ante fallo del flujo.** `solve(..., retries=3)` (también en `AnnularFreeSurface` y `FreeSurface3D`): si el flujo no converge sobre la superficie nueva, vuelven la superficie y los campos de la iteración anterior y se repite ese paso con la relajación a la mitad, hasta `retries` veces; `relaxation` queda con el valor menor para las llamadas siguientes. Un fallo con la relajación ya reducida pasa a ser definitivo (`False`), y un fallo en la primera resolución no tiene a qué volver. Probado inyectando fallos: el hinchamiento es el de la corrida sin fallos a 2e-5 (1.200918 en las dos), con 12 iteraciones frente a 11.
- **`FreeSurface` es 2D.** `along` admite plano ($x$) o axisimétrico ($z$). Para dados de sección cualquiera en 3D, ver la sección 8.

## 8. Superficie libre en 3D (`FreeSurface3D`)

Fuente: `Source/Physics/FreeSurface3D.py`; malla de dado en `Source/Pre_processing/ExtrudedDie.py`; pruebas en `Test/test_free_surface_3d.py`; ejemplo en `examples/Ejemplo_Hinchamiento_Extrudado_3D.ipynb`.

Es la extensión del método de Tanner a una sección cualquiera. El flujo va a lo largo de un eje ($x$ por defecto) y la sección del dado es una curva cerrada en el plano de los otros dos. La superficie es una superficie de corriente que sale del borde del dado: en cada **columna** de nodos de la superficie (los que comparten el mismo punto $(t_1, t_2)$ de la sección en una malla extruida a lo largo del flujo) se integra $d(t_1,t_2)/ds = (u_{t_1}, u_{t_2})/u_s$ desde el borde, con la regla del trapecio, igual que en 2D. Los nodos aguas abajo se mueven en el plano de la sección: un nodo con ángulo $\theta$ y distancia $r$ al centro se desplaza como la superficie a ese ángulo (interpolada en $\theta$) por $r / r_\text{sup}(\theta)$, siempre desde la malla inicial. En 2D esto es $t \to t\,h_\text{nueva}/h_\text{vieja}$.

```python
from Source.Pre_processing.ExtrudedDie import extruded_die_mesh
from Source.Physics.FreeSurface3D import FreeSurface3D

mesh = extruded_die_mesh('circle', 1.0, L1=3.0, L2=6.0, n=2)       # o ('rect', (a, b))
# ... Model(dim=3, ..., psc=ff), condiciones del flujo y solverConfiguration, como en 2D ...
surface = FreeSurface3D(model, mesh.boundary_faces('surface'), lip=0.0, along=0, center=(0.0, 0.0))
surface.solve()
print(surface.swell(), surface.extents())     # razón de áreas y razón de extensión por eje de la sección
```

- `swell()`: área de la sección al final del extrudado sobre la del dado (para un dado redondo, $B^2$). `extents()`: razón de la mayor distancia al centro en cada eje. `outline()` y `profile(k)`: sección final y perfil de una columna, para dibujar.
- `center`: centro de la sección estrellada: el eje de un dado redondo, o la esquina del cuarto que dejan los planos de simetría.
- `history`: como en 2D, `(cambio / H, hinchamiento de área, |u·n|/|u| máximo, iteraciones del flujo, segundos)`. Aquí $|u \cdot n|/|u|$ usa la velocidad media de cada cara frente a su normal, y no baja de unos $3 \cdot 10^{-3}$ en mallas gruesas: sirve de diagnóstico, el criterio de parada es el cambio de la superficie.

**Pruebas** (`Test/test_free_surface_3d.py`, cuarto de dado, hex27, newtoniano):

- `test_plug_flow_does_not_swell`: flujo tapón en dados rectangulares: la superficie no se mueve (5e-15).
- `test_round_die_against_the_axisymmetric_swell`: dado redondo con 5917 nodos: hinchamiento del radio 1.140 frente a 1.127 axisimétrico (dentro del 2 %), igual en $y$ y en $z$ a 1e-3, y un caudal por la superficie de 9e-4 del total. Con mallas más finas (15 841 y 34 241 nodos) baja a 1.134 y 1.132 (medido con `Test/test_free_surface_3d.py`, que no está en la suite por su coste).
- `test_square_die_is_symmetric_in_the_two_axes`: el dado cuadrado se hincha igual en $y$ y en $z$ a 1e-6.
- `test_the_surface_must_start_straight_at_the_lip`: un borde mal situado se rechaza con `ValueError`.

**Sin validar:** no hay en el código valores de referencia para dados rectangulares. Un dado de 6:1 (cálculo grueso, sin comprobar contra la literatura) dio 1.24 en el espesor, por encima del plano 1.19: no sé si es físico o de malla, y no se ha usado en ninguna prueba. **Viscoelástico 3D** (`psc=[ff, ve]`, Giesekus α = 0.2, β = 1/9, continuación en Wi = λU/R, `Test/manual/die_swell_3d_ve.py`; `FreeSurface3D` solo pide `model.solve()` y `model.sol['u']`, así que funciona sin cambios). Dado redondo con 4 753 nodos (90 307 incógnitas), comparado con el axisimétrico 2D (`Test/manual/die_swell_ve.py` con `SWELL_AXI=1`, mismas longitudes L1 = 2, L2 = 5) en dos mallas. B = razón del radio:

| Wi | 3D (4 753 nodos) | 2D (770 nodos) | 2D (2 997 nodos) |
|---|---|---|---|
| 0.01 | 1.1416 | 1.1300 | 1.1261 |
| 0.25 | 1.1519 | 1.1337 | 1.1302 |
| 0.50 | 1.1875 | 1.1708 | 1.1685 |

El 3D reproduce la subida con Wi del axisimétrico. Queda entre 0.015 y 0.019 por encima del 2D fino, casi el exceso que ya tiene en el caso newtoniano (1.144 frente a 1.127), así que parece error de malla gruesa. Respecto de Wi = 0.01 sube +0.010 y +0.046 (3D) frente a +0.004 y +0.042 (2D fino): coinciden a Wi = 0.5; a 0.25 la diferencia es de 0.006 y no sé si es ruido de malla. El 2D tampoco está convergido (baja unas 0.004 al refinar). Solo hasta Wi = 0.5, sin referencia de la literatura.

**Memoria (resuelta):** un proceso acumulaba memoria con las iteraciones de la superficie (unas 27 iteraciones de 90 k incógnitas agotaron 31 GB). La causa no era una fuga de objetos vivos sino un **ciclo de referencias**: los términos de un `System` guardan el sistema y el sistema sus términos, y las matrices grandes que cuelgan de los términos (la base de la ley de las 6 componentes de la conformación 3D, ~840 kB por elemento) esperaban al recolector cíclico de Python, que llega tarde a los objetos antiguos. Medido sin `gc.collect()`: +210 MB por iteración con 15 mil incógnitas y +1.5 GB con 90 mil, con una recuperación de 1 GB a la iteración 9; con la corrección, 603 MB planos en 10 iteraciones. `Model._discard_system` recoge al instante un sistema descartado de más de `model.collect_above_dofs` incógnitas (10 000 por defecto; un `gc.collect()` cuesta unos 44 ms). La prueba lo comprueba con `weakref` y el recolector desactivado. `die_swell_3d_ve.py` permite repartir el barrido en procesos: `--save-dir` guarda la malla y los campos de cada Wi convergido y `--load` continúa desde uno. Un arranque directo en Wi = 0.5 no converge (residuo no finito): hay que continuar desde Wi menores. Coste: 16 min a Wi = 0.01, 21 min a 0.25 y 36 min a 0.5.

**Limitaciones de 3D:**

- La malla debe estar extruida a lo largo del flujo, con el borde en $s = s_0$ y la superficie inicial recta (el constructor lo comprueba).
- La sección debe ser **estrellada** respecto del centro y toda su frontera (salvo los planos de simetría que pasan por el centro) debe ser superficie libre: una superficie libre parcial (una placa ancha con solo las caras de arriba y abajo libres) movería nodos de los planos de simetría.
- Mismas limitaciones que en 2D: sin tensión superficial ni gravedad, ni remallado.
- Coste: unos 2.5 s por iteración con 5917 nodos y unos 20 s con 34 241, y de 9 a 25 iteraciones.

## 9. Superficie libre transitoria, tensión superficial y gravedad (`MovingFreeSurface`)

Fuente: `Source/Physics/MovingFreeSurface.py`, `ff.addBC_FreeSurfaceEdges`. Es la versión no estacionaria: una gota, una onda, la superficie de un líquido que se mueve. Une la condición dinámica con tensión superficial, la cinemática y el paso ALE de [malla_movil.md](malla_movil.md).

**Condición dinámica.** La tracción sobre el fluido es $-(p_{ext} + \gamma\kappa)\,n$, con $\kappa=\nabla_s\cdot n$ (positiva para una gota: dentro la presión es mayor). `flow.addBC_FreeSurfaceEdges(edges, gamma, pressure=0.0)` pone la presión exterior como tracción normal y la tensión superficial como la fuerza de una membrana. En la forma débil, $\int\kappa\,n\cdot v\,dA=\int\nabla_s\cdot v\,dA$ (menos el término de los extremos), y $\nabla_s\cdot(N_i e_a)=e_a\cdot\nabla_s N_i$ con $\nabla_s N=J(J^TJ)^{-1}\partial N/\partial\xi$, $J=dx/d\xi$ de la faceta (una línea en 2D, una cara en 3D). Una superficie de revolución añade la deformación de aro $N\,\delta_{ar}/r$. La fuerza se calcula sobre la geometría actual, sin curvatura explícita, y funciona en 2D, axisimétrico y 3D (la 3D no tiene test).

**La gravedad** es la fuerza de volumen de siempre, `flow.setGravity((0, -g))`. El nivel de la presión lo fija la propia tracción de la superficie: no hay presión de referencia aparte.

**Un paso** (`MovingFreeSurface(model, edges, motion='elastic', fixed=..., planes=[(eje, valor)], semi_implicit=True)`, `march(dt, n_steps, on_step=None)`):

1. Los nodos de la superficie se mueven $dt\,(u\cdot n)\,n$ con la velocidad del paso anterior (condición cinemática explícita). La normal en cada nodo sale de las tangentes de las facetas y se promedia donde se juntan.
2. El interior sigue por `MeshMotion` (pseudo-sólido, con `steps='auto'`), con las paredes fijas (`fixed`) y los planos de simetría por los que los nodos deslizan (`planes`).
3. Se resuelve el flujo del paso sobre la malla nueva, con la convección $u-w$ (`ale_march`).

**Estabilidad.** La tensión superficial explícita exige $dt<\sqrt{\rho h^3/(\pi\gamma)}$ (Brackbill, Kothe y Zemach 1992) y es inestable por encima. Con `semi_implicit=True` (por defecto) se añade $\gamma\,dt\int\nabla_s u:\nabla_s v\,dA$ (más el aro $u_rv_r/r^2$), el cambio de la fuerza mientras la superficie se mueve en el paso (Bänsch 2001, Hysing 2007): el paso deja de estar limitado por la escala capilar.

**Validación** (`Test/test_moving_free_surface.py`, 6 tests, unos 2 min):

| Caso | Referencia | Resultado |
|---|---|---|
| Cilindro estático, $h$ = 0.25 y 0.1 | $p=\gamma/R$ | 1.00000, velocidad parásita 3.6e-5 → 3.7e-6 |
| Esfera estática (axisimétrico) | $p=2\gamma/R$ | 2.00000, velocidad parásita 4.4e-5 → 3.9e-6 |
| Oscilación $n=2$ de un cilindro | Rayleigh $\omega^2=n(n^2-1)\gamma/\rho R^3$, 2.4495 | 2.4428 (0.27 %) |
| Oscilación $n=2$ de una esfera | Rayleigh $\omega^2=n(n-1)(n+2)\gamma/\rho R^3$, 2.8284 | 2.8186 (0.35 %) |
| Onda estacionaria gravedad–capilar, $\lambda=2$, $H=1$ | $\omega^2=(gk+\gamma k^3/\rho)\tanh kH$, 2.1620 | 2.1268 (1.6 %), igual con malla 10 y 16 |
| Onda con $dt$ = 0.05 | misma | 2.1248 estable; el explícito con $dt$ = 0.02 se desordena |

El volumen se conserva a 5·10⁻⁵ en las gotas y a 10⁻⁸ en la onda. En la onda el error de 1.6 % no baja con la malla: es del tiempo (Euler implícito y cinemática explícita, de primer orden).

### 9.1 Línea de contacto con ángulo estático

`flow.addBC_ContactLine(nodes, gamma, angle, tangent)` y `MovingFreeSurface(..., contact=[(eje, valor, ángulo, gamma)])`. En la forma débil de la tensión superficial queda un término de los extremos de la superficie, $-\gamma\,t_s\cdot v$ con $t_s$ la conormal de la superficie en la línea, que vale cero cuando la superficie llega a la pared a 90° y era lo que `addBC_FreeSurfaceEdges` suponía. La condición de Young lo sustituye por $-\gamma\cos\theta\,t_w\cdot v$, con $\theta$ el ángulo estático dentro del líquido y $t_w$ el tangente de la pared que sale del líquido: una fuerza $\gamma\cos\theta\,t_w$ sobre el fluido en el nodo de contacto (por el radio, si es axisimétrico: la línea es una circunferencia). Hacia fuera si $\theta<90°$ (el líquido moja) y hacia dentro si $\theta>90°$.

- La pared del plano `coordenada[eje] = valor` debe dejar deslizar el líquido: simetría (deslizamiento libre) o una ley de deslizamiento. Con no deslizamiento la línea no se puede mover y la fuerza es una singularidad.
- Los nodos de la superficie sobre la pared son la línea de contacto; se mueven por la pared con su velocidad tangencial, no por la normal de la superficie. La pared se da también en `planes` para que sus nodos no salgan de ella.
- Solo 2D y axisimétrico: `addBC_ContactLine` lanza `NotImplementedError` en 3D (haría falta una integral sobre la curva de contacto).

**Validación** (en `Test/test_moving_free_surface.py`):

| Caso | Resultado |
|---|---|
| Casquete de 60°, 90° y 120° en equilibrio (plano y axisimétrico) | fluido en reposo (velocidad 1e-5 de error de discretización) y presión $\gamma/R$ o $2\gamma/R$ a 1e-3 |
| Casquete de 120° con la fuerza de 60° | velocidad de orden uno: el término cuenta |
| Hemisferio que se extiende hasta 60° (axisimétrico) | radio de contacto 1.2772 (casquete exacto, 1.2762) y altura 0.7378 (0.7368): 0.1 % |
| Semidisco que se extiende hasta 60° (plano) | radio 1.3867 (1.3850) y altura 0.8010 (0.7996): 0.1 % |

El volumen se conserva a 2·10⁻³ y la malla sigue válida sin remallar (el seno mínimo de los ángulos baja de 0.68 a 0.36–0.40 con un movimiento del 28 % del punto de contacto).

**Límites.**
- **Línea de contacto solo con ángulo estático** (sección 9.1): sin histéresis ni ley dinámica del ángulo; en 3D no está.
- **Los nodos solo se mueven por la normal.** Una superficie que se estira mucho a lo largo de sí misma, o que se rompe o une, necesita remallado (Fase 5). Con `MeshMotionError` se avisa de que la malla no sigue.
- **Primer orden en el tiempo.**
- **La 3D de la tensión superficial no tiene test** (la formulación es la misma, con la normal de dos tangentes), ni hay un caso con fluido viscoelástico.
- Efectos de Marangoni (tensión según $T$ o la concentración) no están.
