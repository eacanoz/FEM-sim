# Calor con piezas móviles: husillos, rotores y rodetes de acero (`Source/Physics/MovingBody.py`)

Fase D2 de `docs/PLAN_DOMINIOS_MOVILES.md`. Las piezas de D1 (`MovingBody`, una región `χ(x, t)` que se mueve sobre la malla fija) entran en
la ecuación de calor como sólidos: dentro de `χ` el material es el de la pieza y su calor se mueve con ella. Se puede fijar la temperatura de
la pieza o de un núcleo (un husillo atemperado con aceite por el eje). La disipación viscosa calienta la masa, también la de la capa que la
penalización sujeta junto a la pieza.

## 1. La pieza en la ecuación de calor (`ht.addSolidBody`)

    ρc ∂T/∂t + ρc u·∇T − ∇·(k ∇T) = Φ

con `k` y `ρc` del fluido fuera de la pieza y de la pieza dentro. Sobre la ecuación del fluido, el término `ImmersedHeatTerm` añade:

    ∫ χ (k_s − k_f) ∇T·∇v  +  ∫ χ (ρc_s − ρc_f) ∂T/∂t v  +  ∫ a·∇T v  +  ∫ κ_T χ_c (T − T_s) v

* Convección dentro de la pieza: la de su velocidad rígida `u_s`.
  * Si el calor lo lleva el flujo calculado (`setVelocity('u')`), dentro de la pieza ese flujo ya vale `u_s` (lo sujeta la penalización),
    y basta añadir `a = χ (ρc_s − ρc_f) u_s`.
  * Con una velocidad dada `v`, `a = χ (ρc_s u_s − ρc_f v)`.
  * Sin convección (calor solo, pieza que gira en un sólido), `a = χ ρc_s u_s`.
* Temperatura fija: penalización `κ_T = C k_s / h²`, con C = 100, en toda la pieza o en su núcleo `core`. El núcleo es una forma en la
  posición de la pieza en t = 0. La temperatura puede ser un número o una función del tiempo. El calor que se lleva el atemperado es
  `∫ κ_T χ_c (T − T_s) dV` (`body_temperature(model, solid)['heat']`).
* Tiempo: el término se rehace en cada paso (`System.set_time`). La capacidad de la pieza es una masa de peso completo también con
  Crank–Nicolson: su término se divide por θ en el nivel nuevo y no entra en el antiguo.
* Calentamiento de la penalización: con `flow.setViscousHeating`, la potencia `κ χ |u − u_s|²` de la penalización también es fuente de
  calor. Es la cizalla de la capa de fluido que la penalización sujeta junto a la pieza. Con ella, el calor generado es exactamente la
  potencia del par, por la identidad de energía del problema de Stokes discreto. Sin ella faltaría una parte de primer orden en h.

```python
model = Model(..., mat=material('fundido', miu=1000, rho=900, Cp=2000, k=0.2), psc=[ff, ht])
flow, heat = model.physics.fluid, model.physics.heat
flow.setViscousHeating(True); model.physics.setVelocity('u')
body = flow.addMovingBody(MovingBody(Shapes.circle(0.01), RigidMotion((0, 0), omega=10.0)))
solid = heat.addSolidBody(body, k=40.0, rho_cp=3.8e6)                     # acero que conduce y guarda calor
# heat.addSolidBody(body, 40.0, 3.8e6, temperature=200.0, core=Shapes.circle(0.004))   # núcleo atemperado
```

## 2. Medias del período (`PeriodAverage`, `ht.setPeriodAverage`)

Un husillo da una vuelta en una fracción de segundo. El calor necesita `ρc δ²/k ≈ 9 s` para cruzar 1 mm de masa y unos 40 s para cruzar
el acero del husillo. Dentro de un período la temperatura apenas cambia: responde a las medias.

    −∇·((k_f + (k_s − k_f) X) ∇T) + a_c·∇T = ⟨Φ⟩,      a = ρc_f ⟨u⟩ + Σ (ρc_s − ρc_f) ⟨χ u_s⟩,      X = ⟨χ⟩

* `⟨u⟩` y `⟨Φ⟩ = ⟨μ γ̇² + κ χ |u − u_s|²⟩` salen de un barrido cuasi-estacionario a tiempos uniformes en un período.
* `X` y `⟨χ u_s⟩` se toman de 180 posiciones en el período, no solo de los ángulos del barrido. Para una pieza que gira sobre un eje fijo,
  `X` depende solo del radio y `⟨χ u_s⟩` es una rotación libre de divergencia.
* Flujo corregido: `a_c = a − ∇φ`, con `∫ ∇φ·∇v = ∫ a·∇v` para todo `v` del espacio de T (`PeriodAverage.heat_flux`). Así `∫ a_c·∇v = 0`
  para cada función de prueba, y las columnas de la matriz de convección suman cero. El calor que sale es el generado, sea cual sea T.
  * Sin la corrección, el `⟨u⟩` discreto es libre de divergencia solo frente a presiones lineales (Taylor-Hood) o no lo es (PSPG).
  * Con un Péclet de 10³, eso daba un 6 % de calor falso en el doble husillo. La corrección es del tamaño del error de discretización.
* El modelo de calor es otro (`psc=ht`) sobre la malla del barrido. Puede ser estacionario (el estado periódico) o transitorio (el
  calentamiento a lo largo de muchas vueltas).

```python
sweep = quasi_steady_sweep(flow_model, np.linspace(0, T, n + 1)[:-1])
average = PeriodAverage(flow_model, sweep, T)
heat_model = Model(..., mesh=mesh, mat=material('fundido', rho=900, Cp=2000, k=0.2), psc=ht)
heat_model.physics.setPeriodAverage(average); heat_model.physics.setStabilization('SUPG')
heat_model.physics.addSolidBody(screw, k=40.0, rho_cp=3.8e6, temperature=200.0, core=Shapes.circle(5e-3, center))
```

**Por qué no un estacionario en cada ángulo.** Un perfil congelado en un ángulo, con su acero moviéndose a `u_s`, intercambia capacidad
calorífica con la masa en sus caras: el acero ocupa el lugar de la masa, y en un estacionario eso es una fuente de calor falsa. En el doble
husillo, el calor que sale se aparta ±20 % de la potencia de un ángulo a otro, y la temperatura media de los husillos cambia 35 K. Con un
cilindro no pasa, porque es igual en todos los ángulos. Para perfiles que giran: medias del período o marcha transitoria.

**Mallas de Taylor-Hood para el balance.** La potencia del par es la disipación (viscosa más la de la penalización) más `−∫ p div u`. Con
Taylor-Hood ese término es cero: `p` es lineal y `div u` es ortogonal a las presiones lineales. Con elementos lineales queda la compresión
del PSPG, que no calienta. Baja con h desde que la penalización entra en el residuo del PSPG (`docs/fisicas/dominios_moviles.md`), pero en
la sección de doble husillo aún es el 11–19 % de la potencia en mallas de 0.7–1 mm. El balance de calor se cierra igual frente a la
disipación (`average.dissipation`), pero la potencia del par ya no es exactamente la del calor.

**Ayuda a la convergencia.** Con calentamiento viscoso, `quasi_steady_sweep` resuelve cada ángulo primero sin el calentamiento y luego con
él (`staged`). El SUPG del calor toma su parámetro de la velocidad sin su derivada, y un Newton que parte de `u = 0` se arrastra: minutos
frente a 2 s en el doble husillo.

## 3. Validación (`Test/test_moving_heat.py`)

| Caso | Resultado |
|---|---|
| Fuente uniforme en un disco con un cilindro inmerso 10 veces más conductor, en una malla que no lo ve | 1.95 % → 0.89 % (h = 0.05 → 0.025, primer orden); girarlo no cambia nada |
| Couette con calentamiento viscoso, pieza sin atemperar (exacta: `k r T' = 2B²(1/r² − 1/R1²)`) | T al 1.85 % → 0.83 %; pieza uniforme (1e-3); calor por la pared = potencia del par (2e-4) |
| Couette, pieza a T = 0 | calor que se lleva la pieza 6.5 % → 3.1 % (primer orden); pieza + pared = potencia del par (2e-4) |
| Mancha caliente en una pieza que gira, calor solo (sin conducción) | tras un cuarto de vuelta está en (0, 0.5): BDF2 y Crank–Nicolson |
| Tangente del problema acoplado: caja que gira y se traslada, disco atemperado, calentamiento de la penalización | diferencias finitas a 3e-10, estacionario y dentro de un paso de Crank–Nicolson |
| Medias del período de un cilindro (igual en todos los ángulos) | la misma T que el acoplado (7e-5); calor que sale = disipación (1e-9) |
| Medias de un rodete de 2 palas en Taylor-Hood, Péclet 100 con SUPG, sin y con cubo atemperado | pared + cubo = potencia media (1e-9); `X` depende solo del radio |
| Perfiles de Booy con holgura | la holgura entre husillos es la pedida en todos los ángulos (1.000–1.004); sin ella se tocan |

## 4. Ejemplo (`examples/Example_Twin_Screw_Heat_2D.py`)

* **Geometría:** la sección de doble husillo de D1 con 1 mm de holgura entre husillos (`booy_profile(..., clearance=...)`) y la malla
  afinada a 0.3 mm junto al barril y en el engrane, en Taylor-Hood.
* **Condiciones:** 60 rpm, 1000 Pa·s, barril a 220 °C. El barrido de 12 ángulos y las medias tardan 36 s, y el calor 2 s por caso.
* **Husillos sin atemperar:** todo el calor (8.6 kW por metro de husillo, entre 1.9 y 15.8 según el ángulo) sale por el barril. La masa
  llega a 378 °C, porque la sección no se renueva: sin flujo axial es como una cámara cerrada.
* **Husillos atemperados** con un núcleo de 5 mm a 200 °C: los núcleos se llevan el 83 % del calor. La masa llega a 230 °C, con el
  máximo en las holguras de cresta.
* **Malla:** la potencia converge en primer orden. Con 0.30, 0.20 y 0.14 mm en las holguras da 9024, 9223 y 9358 W/m (6 ángulos). En un
  ángulo, frente a una malla ajustada a los husillos (17141 W/m), queda un 9.2, 5.5 y 3.8 % por debajo (`Test/test_extruder.py`): con
  la malla por defecto, el calentamiento es un 9 % bajo.
* **Corrección (D4, 2026-12-06):** las cifras anteriores (6.9 kW/m, 7125–8471 W/m y unos 9500 extrapolados) tenían C = 100 también en el
  interior de los husillos, y la masa se filtraba a través de ellos (un tercio de la potencia). Las medidas de la convergencia tampoco
  eran esas: con aquel código daban 7125, 7327 y 7442 W/m. Ahora el interior lleva `interior_penalty` (`docs/fisicas/dominios_moviles.md`).

Figura: `resultados_vtk/calor_doble_husillo.png`.

## 5. Limitaciones

* **Precisión en las holguras:** primer orden en h junto a la pieza, como el flujo de D1. Las holguras de 1 mm necesitan malla fina, y aun
  así la potencia queda unos puntos baja (arriba). La fracción de volumen por subceldas se probó en D4 y no se adoptó.
* **Propiedades del fluido:** la conductividad y la capacidad del fluido deben ser constantes con piezas en la ecuación de calor (sin
  `setConductivityLaw` ni `setHeatCapacityLaw`).
* **Medias del período:** la pieza debe girar sobre un eje fijo para que `⟨χ u_s⟩` sea libre de divergencia (otra cinemática periódica
  funciona, pero el flujo corregido lleva más corrección). La viscosidad debe ser independiente de T o tomarse a una temperatura fija. Para
  `μ(T)`, iterar a mano: barrido con la T de las medias y medias de nuevo.
* **Sección 2D:** sin flujo axial, el estado estacionario es el de una sección cerrada. La temperatura de una extrusora con caudal necesita
  la geometría 3D (D4).
* **Axisimetría:** la pieza solo puede trasladarse a lo largo del eje.
