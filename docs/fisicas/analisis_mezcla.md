# Análisis de mezcla: partículas, estiramiento y segregación (`Source/Post_processing/Mixing.py`)

Fase D3 de `docs/PLAN_DOMINIOS_MOVILES.md`. Parte de una velocidad ya calculada: un barrido cuasi-estacionario con piezas móviles
(`quasi_steady_sweep`), un estudio transitorio o un flujo estacionario. A partir de ella da la mezcla distributiva (cómo se reparten dos
grupos de fluido) y la dispersiva (cuánto se estira y qué tipo de flujo ve cada elemento de fluido).

## 1. Velocidad en el espacio y en el tiempo (`FlowHistory`)

* **En el espacio:** interpolación lineal en los símplices de esquina de la malla, como en `Analysis.sample` (los T6 y Q9 se dividen en
  subtriángulos y los hexaedros en 6 tetraedros). El gradiente `L = ∇u` es el de esa interpolación, constante en cada símplice.
* **En el tiempo:** lineal entre los campos guardados. Con `period`, la serie se repite (medio giro para un perfil de dos filetes).
* **Localización:** un árbol k-d de los centroides de los símplices. Primero se prueba el símplice del paso anterior y luego los 8 y los 32
  más cercanos; si no basta, se revisan todas las cajas (`PointLocator`).

```python
flow = Mixing.FlowHistory.from_sweep(model, sweep, period=T)   # barrido con piezas que se mueven
flow = Mixing.FlowHistory.from_model(model)                    # estacionario, o todos los pasos de un transitorio
flow = Mixing.FlowHistory(mesh, [u0, u1, ...], times, period)  # campos nodales cualesquiera
```

## 2. Trayectorias y líneas materiales (`track`)

    dx/dt = u(x, t),     dm/dt = L(x, t) m

Ambas ecuaciones se integran con Runge–Kutta clásico de 4.º orden. Si un paso sale de la malla, se parte por la mitad hasta 4 veces. Si
sigue fallando, la partícula sale en el centro del último subpaso (`exit_time`, con una precisión de `dt/32`). Por cada partícula se
guarda:

| Campo | Definición |
|---|---|
| `log_stretch` | `ln λ`, con `λ = |m(t)| / |m(0)|` el estiramiento de una línea material (orientación inicial al azar o `directions`). `m` se renormaliza en cada paso, así que no desborda en flujo caótico |
| `strain` | deformación acumulada `∫ γ̇ dt`, con `γ̇ = √(2 D:D)` |
| `flow_type` | media temporal de `λ_MZ = |D| / (|D| + |Ω|)` (Manas-Zloczower): 0 rotación, 0.5 cizalla, 1 elongación |
| `efficiency` | media temporal de la eficiencia de estiramiento de Ottino, `e = (m·D·m) / |D|`. Su máximo es `√((d−1)/d)`: 1/√2 en 2D y √(2/3) en 3D |
| `exit_time`, `exit_position` | momento y lugar en que la partícula salió de la malla |
| `pushes` | veces que la partícula se devolvió fuera de una pieza móvil |

**Piezas móviles.** La velocidad penalizada dentro de la pieza es casi rígida. Una partícula de la capa junto a su superficie (un
elemento de espesor) puede derivar hacia dentro, y una vez dentro giraría con la pieza para siempre. Al final de cada paso, la partícula
que ha quedado dentro vuelve a la superficie: se mueve a lo largo del gradiente de la función de nivel hasta quedar a una milésima del
tamaño de la malla fuera de ella (`FlowHistory.push_out`). El número de veces no depende de los ángulos del barrido (12, 24 o 48 por medio
giro dan lo mismo), sino del espesor de la capa. Por eso `pushes` mide sobre todo cuánto fluido viaja pegado a la pieza. Con elementos
lineales, la compresión del PSPG dentro de las piezas añadía muchas más; desde que la penalización entra en el PSPG
(`docs/fisicas/dominios_moviles.md`) son unas 4 veces menos.

## 3. Liberación de partículas

* `seed_points(model_o_flow, n, t, region)` reparte puntos al azar en el fluido: dentro de la malla, fuera de las piezas en el instante
  `t` y, si se da, dentro de `region(x, y[, z])`.
* `inlet_particles(model, entrada, n)` los coloca sobre una entrada, con la misma densidad en toda ella (también hay partículas en las
  zonas lentas junto a las paredes). Cada partícula lleva como peso el caudal `−(u·n) dA` (con `2πr` en axisimetría), y los pesos suman
  el caudal de la entrada.

## 4. Medidas

* **Distribución de tiempos de residencia** (`tracks.residence_time()`): `E(t)` (densidad), `F(t)` (acumulada, por intervalos y sin
  ellos: `t_sorted`, `F_sorted`), media, varianza, mínimo y fracción que salió, todo ponderado con los pesos. Con pesos de caudal es la
  distribución del fluido que sale, cuya media es `V/Q`.
* **Segregación** (`segregation(points, labels, cells, bounds)`). Se cuentan los grupos de partículas en una rejilla de celdas:
  * *índice de entropía* `S / S_max`, con `S = Σ_j (N_j/N) H_j`, `H_j = −Σ_s p_js ln p_js` y `S_max` el valor con las proporciones
    globales en cada celda. Vale 0 si los grupos están separados y 1 si están mezclados, con cualquier número de grupos;
  * *intensidad de segregación* de Danckwerts, `σ² / (c̄ (1 − c̄))` para la fracción del primer grupo. Vale 1 separado y 0 uniforme; con
    partículas al azar ronda `1 / partículas por celda`, así que conviene tener decenas por celda;
  * *escala de segregación* de Danckwerts: la integral de la correlación de la fracción entre celdas hasta su primer cero, es decir, el
    tamaño de los grumos sin mezclar.
* **Campos** (sin partículas): `flow_type(mesh, u)` da `λ_MZ` en los nodos, y `velocity_gradient(mesh, u)` da el gradiente nodal o por
  símplice.
* **ParaView:** `tracks.to_vtk(base, labels)` escribe una nube de puntos por instante guardado y la colección `base.pvd`, con
  `id`, `log_stretch`, `strain` y `label`.

## 5. Validación (`Test/test_mixing.py`)

| Caso | Resultado |
|---|---|
| Localizador frente a `Analysis.Locator` (triángulos, cuadriláteros, hexaedros) | mismos puntos dentro y fuera; campo lineal exacto (1e-12); el símplice de partida se usa si acierta |
| Rotación `(−y, x)`, cizalla `(y, 0)`, elongación `(x, −y)`, rotación 3D | posiciones al 1e-6; `ln λ` = `½ ln(1 + γ²)` y `t` al 1e-6; `strain` = γ; `λ_MZ` = 0, 0.5 y 1; eficiencia 1/√2 |
| Campo que cambia en el tiempo con período 1 | desplazamiento (½, ½) por período, exacto; salida por la pared al `dt/16` |
| Poiseuille plano resuelto con Taylor-Hood (L = 2, H = 1, U = 1), 400 partículas en la entrada | pesos = caudal al 1 %; tiempo medio 1.993 (exacto `V/Q` = 2); mínimo 1.3328 (exacto 4/3); `F(t)` frente a la exacta `3e² − 2e³` a 0.03 |
| Mitades, etiquetas al azar, franjas, tres grupos | índice 0 / >0.99; intensidad 1 / ≈ 1/N por celda; franjas la mitad de anchas dan la mitad de escala (0.4–0.6) |
| Tanque con rodete de 2 palas, barrido de 12 ángulos, 600 partículas durante 2 vueltas | ninguna sale, ninguna queda dentro de una pala (0.38 devoluciones por partícula), `ln λ` medio 1.68, `λ_MZ` medio 0.58, índice de entropía 0 → 0.59 |

Ejemplo: `examples/Example_Twin_Screw_Mixing_2D.py`, la sección de doble husillo de `Example_Twin_Screw_2D.py` con 3000 partículas en dos
colores durante 6 vueltas. El barrido de 24 ángulos tarda unos 28 s y el trazado 48 s. El índice de entropía sube de 0 a 0.9 hacia la
cuarta vuelta y luego oscila entre 0.88 y 0.91, y `ln λ` medio llega a 11.4. `λ_MZ` es casi elongacional en el engrane y de cizalla en las
holguras. Ninguna partícula sale, y cada una se devuelve 3.7 veces fuera de un husillo en las 6 vueltas (6 con C = 100 en el interior de
los husillos, cuando la masa se filtraba por ellos, y 19.5 antes de que la penalización entrara en el PSPG).
Figura: `resultados_vtk/mezcla_doble_husillo.png`; partículas: `mezcla_doble_husillo.pvd`.

## 6. Limitaciones

* La velocidad es lineal por símplice, así que en Taylor-Hood se pierde el orden cuadrático en las trayectorias.
* El campo entre dos ángulos de un barrido es la media lineal de ambos, no el de la pieza en la posición intermedia. Con piezas que giran,
  el ángulo entre campos debe ser menor que el ancho de las crestas (24 ángulos por medio giro son 7.5°; la cresta del ejemplo mide 25°).
* La capa de penalización junto a la pieza tiene el espesor de un elemento: las partículas que viajan por ella se devuelven fuera
  (`pushes`), pero su estiramiento allí es el de un flujo casi rígido.
* En 2D no hay transporte axial: el doble husillo en sección mide la mezcla en el plano. El tiempo de residencia de una extrusora
  necesita la geometría 3D (fase D4).
* Partículas pasivas, sin inercia ni difusión, y sin rotura de gotas (para la dispersiva se usan `λ_MZ` y la deformación acumulada como
  indicadores).
