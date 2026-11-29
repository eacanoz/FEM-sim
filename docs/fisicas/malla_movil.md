# Movimiento de malla (`MeshMotion`)

Fuente: `Source/Simulation/MeshMotion.py`. Es un auxiliar, no una física: recibe el desplazamiento de unos nodos de frontera y propaga el movimiento al interior de la malla, sin cambiar la topología. Devuelve coordenadas, que `Model.moveNodes` aplica. Sirve para cualquier problema de dominio que cambia de forma; hoy lo usan `FreeSurface` y `FreeSurface3D`.

## 1. Métodos

Ambos se resuelven por elementos finitos sobre la malla de referencia (o sobre la actual, por incrementos), en 2D (también el plano meridiano axisimétrico) y en 3D, con cualquier elemento del código.

- `'laplace'`: $\nabla\cdot(k\nabla u)=0$ en cada componente del desplazamiento. Barato.
- `'elastic'` (por defecto): pseudo-sólido, elasticidad lineal isótropa (deformación plana en 2D) con $\nu$ configurable. Resiste mejor el cortante de los elementos: aguanta más movimiento sin invertirlos.

En ambos, el coeficiente de cada elemento es $(\bar V/V_e)^{\chi}$ (`stiffening`, $\chi=1$ por defecto): los elementos pequeños, que se invertirían primero, se mueven casi como sólidos rígidos y los grandes absorben la deformación. $\chi=0$ es uniforme.

## 2. Uso

```python
from Source.Simulation.MeshMotion import MeshMotion

motion = MeshMotion(mesh, method='elastic', stiffening=1.0, nu=0.3)
motion.fix_where(lambda x: x[:, 0] < 1e-9)                       # pared: todas las componentes a 0
motion.fix_where(lambda x: x[:, 1] < 1e-9, components=1)         # simetria: solo la normal; los nodos deslizan
xy = motion.move(nodes, values, components=None, steps=1)        # coordenadas; displacement(...) da el desplazamiento
model.moveNodes(xy)
```

- `fix(nodes, components, value)`, `fix_where(selector, components, value)` y `release(nodes)` fijan o liberan componentes de nodos. El selector recibe las coordenadas de referencia `(n, dim)`.
- `move`/`displacement(nodes, values, components, steps)`: los nodos dados toman `values` (`(n,)` o `(n, k)` para las `k` componentes), medido desde la configuración de referencia.
- `steps > 1` reparte el movimiento en incrementos iguales, cada uno sobre la malla tal como queda. Avisa si algún incremento invierte elementos.
- `steps='auto'` elige los incrementos: intenta todo el movimiento de una vez y, si la malla deja de ser válida (elementos invertidos, razón mínima del jacobiano por debajo de `min_quality`, 0.01 por defecto, o un incremento que se lleve más del 30 % de la calidad), lo divide a la mitad hasta que lo es; vuelve a crecer solo donde la malla apenas lo nota. `last_steps` dice cuántos hizo. Si ni un incremento de 1/4096 lo sigue, lanza `MeshMotionError`: hace falta remallar o cambiar de método.
- `smooth(coords, iterations, relax)`: suavizado laplaciano del interior. Los vértices libres van hacia la media de los que comparten elemento; la frontera de la malla y las componentes fijadas con `fix` no se mueven, y los nodos de medio lado de los elementos cuadráticos vuelven a las aristas. Una iteración que baje la razón mínima se reduce a la mitad o se descarta. Devuelve coordenadas; la referencia no cambia.
- `rebase(coords)`: toma una configuración (por defecto la malla actual) como nueva referencia, para seguir moviendo por etapas.
- `element_quality(coords)`: razón mínima de cada elemento, para localizar los que limitan el movimiento.
- `quality(coords)` devuelve `(razón mínima del jacobiano, media, elementos invertidos)`, la razón respecto del jacobiano de referencia del elemento.
- Con un paso, la factorización de la matriz se guarda y se reutiliza mientras los grados de libertad fijados no cambien: la superficie libre mueve los mismos nodos con otros valores en cada iteración.

## 3. Superficie libre

`FreeSurface(..., motion=None | 'elastic' | 'laplace' | MeshMotion, motion_steps=1)` y `FreeSurface3D(...)` aceptan el método. Sin él, siguen con el mapa proporcional de siempre. Con él, el constructor fija el dado (todo lo que está en $s\le s_0$), el plano o eje de simetría (solo la componente transversal, el nodo desliza) y el plano de salida (solo la componente a lo largo del flujo), y las iteraciones prescriben el desplazamiento de la superficie.

## 4. ALE transitorio (`ale_march`, `Model.moveNodes(xy, dt)`)

Fuente: `Source/Simulation/ALE.py`. En un estudio transitorio la malla se mueve entre pasos y la convección del flujo usa la velocidad del fluido respecto de la malla, $u - w$.

- `model.moveNodes(xy, dt=...)` mueve los nodos y guarda la velocidad de malla $w = (x_{new} - x_{old})/dt$ en `model.mesh_velocity`. Sin `dt` la borra (movimiento estacionario, como el de `FreeSurface`). `model.solve()` rearma el sistema sobre la configuración nueva.
- `FlowTerm` (compilado y numpy) lee `mesh_velocity` y la usa en la convección $\rho (u-w)\cdot\nabla u$, en el peso SUPG y en la velocidad de $\tau$. Sin velocidad de malla el código es el de siempre: no cambia ningún resultado.
- `ale_march(model, motion, dt, n_steps, on_step=None)` avanza `n_steps` pasos: en cada uno llama a `motion(t, xy)` para las coordenadas nuevas, las aplica con `moveNodes(dt)` y resuelve un paso de Euler implícito desde el estado actual. Devuelve `times`, `coords` y `fields` de cada instante; al terminar restaura la configuración del solver. `motion` puede ser una traslación, una función de $t$ o un `MeshMotion.move(...)` con el desplazamiento de la frontera de ese instante.

**Por qué no hay que transferir nada:** las incógnitas son los valores nodales y siguen a los nodos; su derivada temporal en un nodo es la que el esquema de tiempo ya calcula. Masa, estabilización y condiciones de contorno se evalúan en la configuración del paso (todo en $t_{n+1}$).

**Ley de conservación geométrica.** La convección está escrita en la forma no conservativa $(u-w)\cdot\nabla u$, de modo que un campo uniforme da residuo cero para cualquier velocidad de malla: la ley se cumple para cualquier movimiento (se comprueba con un flujo uniforme y una malla que se mueve al azar en cada paso).

**Límites.**
- **No probado por separado:** la transferencia de masa y la turbulencia comparten `FieldConvectionTerm` con el calor, que sí está probado, pero no tienen test ALE propio. La distancia a la pared de la turbulencia no se recalcula para una pared que se mueve.
- **Solo Euler implícito.** BDF2 y los esquemas centrados en el tiempo necesitan el nivel viejo sobre la malla vieja, y `ale_march` pierde el historial al resolver un paso por llamada. La precisión temporal es de primer orden.
- **Física que usa `mesh_velocity`:** el flujo (`FlowTerm`), la convección de cualquier campo por la velocidad del flujo (`FieldConvectionTerm`: calor, transferencia de masa, turbulencia; compilada y numpy) y la conformación viscoelástica (`conformation_law`, cuyo transporte y flujo SUPG usan $u-w$ y cuya deformación de aro y calentamiento usan la velocidad del fluido). Un campo convectado por una velocidad dada que no es un campo del modelo (`setVelocity((1, 0))`) lanza `NotImplementedError` con una malla móvil, en vez de dar un resultado erróneo. Darcy y Hele-Shaw no convectan sobre la malla.
- **Las condiciones de velocidad en una pared móvil las pone el usuario:** el nodo de la pared lleva la velocidad de la pared, no la de la malla de forma automática.

## 5. Remallado y transferencia de campos (`Source/Pre_processing/Remesh.py`)

Cuando la malla se degrada tanto que `MeshMotion` no la sigue (`MeshMotionError`), o su calidad baja de lo que la solución necesita, se malla de nuevo el dominio desde su contorno actual y se interpolan los campos. `remesh_2d` es para 2D (plano o el meridiano axisimétrico) y `remesh_3d` para 3D.

- **`remesh_2d(mesh, size=None, scale=1.0, order=None)`**: devuelve una `Mesh` nueva (gmsh) del dominio que acota `mesh` ahora. Cada grupo de contorno con nombre (`mesh.groups`) pasa a ser una curva por sus nodos (una recta si son colineales, si no una spline), con el mismo nombre: las condiciones del modelo se ponen de nuevo por nombre. El tamaño sigue a la malla vieja alrededor de cada punto (por defecto), o es un número o una función `h(x, y)`, por `scale`. Triángulos o cuadriláteros, lineales o cuadráticos como antes. Admite agujeros; un grupo que cierra un lazo se parte en dos curvas. Todo el contorno debe estar en grupos con nombre (una malla de `generate2DMesh` no los tiene y da `ValueError`).
- **`remesh_3d(mesh, size=None, scale=1.0, order=None)`**: lo mismo en 3D, para tetraedros (tet4 o tet10 como la malla vieja o `order`) a partir de una malla de tetraedros o hexaedros. Las caras de cada grupo de contorno (`mesh.groups`; un cuadrilátero se corta por su diagonal corta) forman una superficie discreta de gmsh por grupo; `classifySurfaces` y `createGeometry` las reparametrizan (un grupo que no es un disco topológico puede partirse en varias superficies, todas con su nombre; los filos entre grupos se conservan porque un grupo nunca se une a otro), se mallan con el tamaño pedido (por defecto el de la malla vieja, `scale`, o una función `h(x, y, z)`), y el volumen que cierran se rellena con tetraedros (Delaunay y la optimización de Netgen). Las cáscaras que no son la mayor son cavidades. Conserva los nombres de los grupos y la región (una sola: las interfaces entre regiones no se conservan); todo el contorno debe estar en grupos con nombre (sin grupos, uno solo, `boundary`). `locate`, `transfer`, `scaled_jacobian` (el de `Quality.shape_quality`, 0.707 en un tetraedro regular) y `element_sizes` funcionan en 3D; `locate` reintenta con 64 y 256 candidatos los puntos que no halló (los centroides de elementos alargados no son los más cercanos).
- **`locate(mesh, points)`** da el elemento y las coordenadas de referencia de cada punto (Newton sobre la aplicación isoparamétrica de los 16 elementos de centroide más cercano); un punto que cae fuera por un poco (el círculo redibujado) va al elemento donde queda menos fuera, con sus coordenadas dentro. Devuelve también cuánto cae fuera.
- **`transfer(mesh, fields, new_mesh)`** interpola con las funciones de forma de la malla vieja los campos nodales `{nombre: (n_nodos, ...)}`. No conserva integrales (masa, cantidad de movimiento) elemento a elemento, y un tensor de conformación casi singular puede salir de las matrices definidas positivas.
- **`scaled_jacobian(mesh)`** da el seno mínimo del ángulo en los vértices de cada elemento (1 para ángulos rectos; negativo si está invertido), la medida de cuándo remallar.

**Marcha con remallado (2D y 3D):** `march_remeshing(build, model, free, dt, n_steps, quality_min=0.3, size=None, scale=1.0, remesh_every=None, on_step=None, on_remesh=None)` (`Source/Physics/MovingFreeSurface.py`) avanza como `MovingFreeSurface.march` y, cuando `scaled_jacobian` baja de `quality_min` o cada `remesh_every` pasos, remalla, transfiere los campos y sigue. `build(mesh)` devuelve `(model, free)` configurados sobre la malla nueva (condiciones por nombre de grupo, solver, `MovingFreeSurface` con las mismas opciones), sin campos iniciales: se transfieren. Devuelve un resultado de `ale_march` por malla (`segments`), los tiempos de remallado, y el modelo y la superficie finales. En un modelo 3D usa `remesh_3d` (la malla nueva es de tetraedros) y el jacobiano escalado de `Quality.py`, cuyo valor para un elemento regular es 0.707, así que `quality_min` es del orden de 0.1; `build(mesh)` debe poner las condiciones por nombre de grupo (`mesh.boundary_faces('nombre')`).

**Validación** (`Test/test_remesh.py`, 7 tests, 1 min):

| Caso | Resultado |
|---|---|
| Cuarto de disco remallado | mismos grupos, radio del contorno a 9e-5, área 0.785385 (π/4 = 0.785398), ángulos tan buenos como los viejos |
| Anillo (agujero) y tamaño graduado | área 2.35608 (3π/4 = 2.35619); elementos 0.079 cerca del punto refinado y 0.387 lejos |
| Transferencia a otra malla | campo lineal a 1e-6, vectorial a 8e-7, cuadrático a 1.1e-4 (contorno curvo); el 91 % de los nodos nuevos cae dentro de la malla vieja, el resto a menos de 5e-6 |
| Gota de Rayleigh con remallado cada 80 pasos (4 remallados, nodos 437 → 670) | ω = 2.4430 (2.4495 de Rayleigh; sin remallar, 2.4428); área conservada a 3e-5 |
| Disparo por calidad | remalla solo cuando `scaled_jacobian` baja de `quality_min`, nunca con 0 |

**Validación 3D** (`Test/test_remesh_3d.py`, 5 pruebas, ~2 min; referencias que no usan el remallado):

| Caso | Resultado |
|---|---|
| Cubo de hexaedros llevado por una aplicación afín F con los nodos interiores sacudidos (374 de 512 hexaedros invertidos) | 1244 tetraedros, jacobiano escalado mín. 0.117, razón de aspecto máx. 4.5; volumen 1.308000 = det F a 1e-9; el área de cada una de las 6 caras es la exacta det F·F⁻ᵀ·n a 1e-9; mismos 6 nombres |
| Campo lineal transferido (tet4 y tet10) | exacto a 1e-15 |
| Campo cuadrático | exacto en tet10 recto (3e-15); en tet4 error 4.5e-2 → 1.2e-2 al partir h (razón 3.8, orden 2) |
| Cilindro R 0.5, L 2, estirado por diag(1.3, 0.8, 1.1) y con el interior sacudido (35 de 1096 tetraedros invertidos) | volumen exacto 1.79699; caras viejas −1.97 %; remallado −4.9 % (695 elementos), con `scale=0.5` −2.7 %: lo que pierden las facetas, orden h²; el volumen del contorno nuevo coincide con el de los tetraedros a 1e-6; mismos grupos y región; jacobiano escalado mín. 0.11 |
| Onda estacionaria en un tanque 3D (hex27, amplitud 0.02, 30 pasos con un remallado a t = 0.3 que pasa a tet10) frente a la misma marcha sin remallar | elevación en la esquina +0.00655 frente a +0.00721 (3 % de la amplitud); salto de volumen 4e-6; jacobiano escalado mín. 0.137 |
| Tet10 (`order=2`), `scale=2`, contorno con una cara sin grupo | tet10 con caras tri6; `scale=2` da menos de la mitad de elementos; la cara sin grupo da `ValueError` |

**Límites.**
- **El tamaño solo sigue a la malla vieja en el interior por vecindad:** un refinamiento fino no resuelto (una capa límite) se pierde si el tamaño viejo no la veía; use `size`.
- **La interpolación suaviza:** cada remallado añade un pequeño error de interpolación y no conserva exactamente la masa; con remallados frecuentes la solución se difunde. En el caso de la gota el área cambió 3e-5 en cuatro remallados.
- **Un solo tipo de elemento de la malla vieja** (el de `from_gmsh_model`); varias regiones se tratan como una.
- **Ni la conservación de campos ni el remallado adaptativo por error** (solo por forma).
- **3D (`remesh_3d`): la superficie es la faceta vieja.** La geometría que se reconstruye es la de las caras de la malla deformada (planas a trozos), no la del CAD: los nodos nuevos caen sobre esas facetas y el volumen pierde lo que pierden las facetas de una pared curva (orden h²), más si el tamaño nuevo es mayor que el de la superficie vieja. Con `scale=0.5` la pérdida baja. Una malla de CAD con superficie exacta debe remallarse desde el CAD. Los tetraedros nuevos no son tan buenos como los del generador de gmsh sobre geometría analítica (jacobiano escalado mínimo ≈ 0.1–0.2). Los hexaedros no se regeneran (sale una malla de tetraedros).

## 6. Validación

`Test/test_mesh_motion.py` (9): un movimiento de frontera afín se sigue exacto en quads, triángulos, cuadráticos y hexaedros (ambos métodos); el rigidecimiento mantiene válida una malla graduada; las componentes fijadas permiten deslizar; un giro de 70° invierte la malla en un paso y no con 40 incrementos; calidad de una malla invertida (espejo); traslación sólida en 3D. Fase 2: los pasos automáticos hacen un solo incremento si basta, dividen el giro de 70° sin invertir nada y rechazan con `MeshMotionError` el de 140°, que ningún incremento puede seguir (la razón mínima del jacobiano también cae a 0.001 con 640 incrementos fijos); el suavizado devuelve una malla de 64 quads sacudida de razón mínima 0.51 a 0.96 (0.56 → 0.90 en triángulos, 0.61 → 0.98 en cuadriláteros de 9 nodos, 0.64 → 0.95 en triángulos de 6) sin mover la frontera ni la componente fijada; `rebase` y `element_quality`.

`Test/test_ale.py` (flujo, 6 de sus 9 tests): un flujo uniforme se mantiene exacto con cualquier movimiento aleatorio de la malla; **invariancia de Galileo**: la cavidad vista desde un sistema que se traslada (malla a $V$, todas las velocidades $V$ más) da, en cada paso, la velocidad del sistema fijo más $V$ con diferencia de $6\cdot10^{-16}$ en velocidad y $3\cdot10^{-15}$ en presión, en el camino compilado y en el numpy, y sin la velocidad de malla la diferencia es 0.26; los dos caminos dan lo mismo sobre una malla que se deforma ($4\cdot10^{-17}$); el vórtice de Taylor–Green (solución exacta) sobre una malla cuyos nodos interiores oscilan 0.3 del elemento tiene error $7.2\cdot10^{-3}$, $4.0\cdot10^{-3}$ con $dt$ = 0.1 y 0.025 (malla fija: $9\cdot10^{-4}$), mientras que sin $w$ el error es $3.4\cdot10^{-2}$ y no depende de $dt$.

Con el calor y el viscoelástico, `Test/test_ale.py` (9): invariancia de Galileo del calor (cavidad con temperatura, SUPG; diferencia de $10^{-15}$ en $T$, compilado y numpy; sin $w$ la diferencia es 0.36); invariancia de Galileo del flujo viscoelástico de Giesekus (cavidad cerrada con Taylor–Hood, $Wi=0.5$, la conformación cambia en 3.8): $4.7\cdot10^{-15}$ en $b$, $3.6\cdot10^{-15}$ en $u-V$ y $4.9\cdot10^{-13}$ en $p$, y sin $w$ la diferencia en $b$ es 1.9; y la convección con velocidad dada se rechaza con una malla móvil.

`Test/test_free_surface.py` y `Test/test_free_surface_3d.py` comparan con el mapa proporcional. Plano y axisimétrico, elástico y Laplace: mismo hinchamiento dentro del 0.5 % (axisimétrico 1.1333 frente a 1.1336), sin elementos invertidos y con razón mínima del jacobiano 0.9. Dado cuadrado 3D, hex27: razón de área 1.3028 frente a 1.3024, razón mínima 0.29, sin elementos invertidos; unos 40 s con la factorización guardada (110 s sin guardar).

## 7. Limitaciones

- **Movimientos grandes.** Con `steps = 1` es la solución lineal sobre la malla inicial; para movimientos grandes use `steps='auto'`. Hay movimientos (un giro de 140° de un borde) que ninguna partición sostiene: es el límite de la topología fija.
- **Calidad.** `quality()` mide cuánto cambió el volumen de cada elemento (razón del jacobiano), no su forma: una cizalla afín la deja en 1 y cierra los ángulos. `shape_quality()` (`Source/Pre_processing/Quality.py`, también como `MeshMotion.shape_quality`) da, por elemento y en 2D y 3D con cualquier elemento, el **jacobiano escalado** (el menor sobre los vértices de $\det(e_1, \dots, e_d)/\prod|e_i|$ con las aristas que salen del vértice: el seno del ángulo en 2D, 0.707 en un tetraedro regular, negativo si está invertido) y la **razón de aspecto** (arista más larga sobre la más corta). Contra la geometría elemental (cubo 1, tetraedro regular $\sqrt{1/2}$, hexaedro cizallado $\sin\theta$, caja 1×2×4 de razón 4) y contra `Remesh.scaled_jacobian` en 2D a 1e-13; con una cizalla $x \to x + 8y$, `quality()` da 1.000 y el jacobiano escalado 0.124. El suavizado sigue sin mirar la forma.
- **Remallado 3D** (`remesh_3d`, sección 5): se reconstruye la geometría desde la superficie deformada, se malla con gmsh y se transfieren los campos con `locate` y `transfer`. `march_remeshing` lo usa en 3D con `MovingFreeSurface`; `FreeSurface3D` (superficie libre estacionaria) no remalla.
- **Matrices de elemento densas.** El ensamblado del pseudo-sólido se hace por bloques de 2000 elementos (`_stiffness(coords, chunk=2000)`): la matriz es la misma (1e-12) y el pico de memoria baja de 204 a 59 MB (elástico) y de 152 a 35 MB (Laplace) en un hex27 de 512 elementos, y sigue al tamaño del bloque en vez de al de la malla. Queda la factorización de la matriz global, que en 3D crece con el llenado.
- **No mueve superficies en el espacio** (mallas de lámina): da error, por decisión; una lámina no tiene interior que seguir al borde.
