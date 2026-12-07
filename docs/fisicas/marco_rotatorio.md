# Marco rotatorio con inercia (MRF / SRF): `ff.addRotatingFrame`

Un tanque agitado sin deflectores, o un rotor en una carcasa redonda, tiene un flujo que no cambia visto desde la pieza que gira. En el marco
de la pieza basta un problema estacionario, sin marcha en el tiempo. A diferencia del flujo reptante de D1, aquí la inercia cuenta (agua,
jarabes, suspensiones), y el cambio de marco trae las fuerzas de Coriolis y centrífuga. Plan: `docs/PLAN_DOMINIOS_MOVILES.md` (fase D5).
Código: `Source/Physics/RotatingFrame.py`, el término no lineal del flujo (`FlowTerm`) y la malla de tanque `Source/Pre_processing/StirredTank.py`.

## 1. Formulación: velocidad absoluta en el marco que gira

La incógnita es la velocidad `u` en el marco inercial, en todo el dominio. En una zona que gira a `Ω` alrededor del punto `c`, las
ecuaciones se escriben en el marco de la zona:

    ρ ((u − u_f) · ∇) u + ρ Ω × u − ∇·(2 μ ε(u)) + ∇p = f,        ∇·u = 0,        u_f = Ω × (x − c)

* **Convección con la velocidad relativa** `u_r = u − u_f`. `ρ Ω × u` reúne Coriolis y centrífuga: con `u = u_r + u_f`,
  `ρ (u_r·∇u + Ω×u) = ρ (u_r·∇u_r + 2 Ω×u_r + Ω×(Ω×r))`.
* **Fuera de las zonas** `u_f = 0` y `Ω = 0`: Navier-Stokes en el marco inercial. `u` es la misma velocidad física a los dos lados del
  borde de una zona, así que el borde no necesita condición: ni interpolación ni salto. Es la formulación que usan los códigos comerciales
  para el MRF.
* **Esfuerzo viscoso** el de `u`: un giro rígido no deforma el fluido.
* **Condiciones de contorno en velocidad absoluta.** Pared fija del tanque, `u = 0`. Pared de la pala o de un rotor que gira con la zona,
  `u = Ω × (x − c)`: `flow.addBC_VelocityEdges(caras, frame.wall_velocity)`.
* **Presión:** la misma presión física en todo el dominio. Lleva la parábola centrífuga `ρ Ω² r² / 2` del fluido que gira.

### Implementación

* `u_f` entra en `FlowTerm` como la velocidad de una malla, en el mismo lugar que el ALE. Así la convección, el peso de SUPG, el τ de la
  estabilización y el LSIC usan la velocidad relativa.
* `ρ Ω × u` entra en las filas de Galerkin y en el residuo de momento del PSPG y del SUPG, con su tangente exacta. Con marcos, `FlowTerm`
  usa su camino de numpy.
* **Necesita inercia** (`setInertia`): sin ella no hay Coriolis ni centrífuga. Planos y 3D, P1 con PSPG o Taylor-Hood. La axisimetría no
  vale: no tiene componente de giro.
* **La zona** son los elementos cuyo centroide cae en `region`. `region` puede ser:
  * una forma de `Shapes.py`,
  * una función de los puntos,
  * un nombre de `mesh.regions`,
  * ids de elementos o una máscara,
  * `None`: todo el dominio, SRF.

  El borde sigue las caras de los elementos. Varias zonas deben ser disjuntas.

### Cuándo es exacto

* **Exacto** si la geometría se ve igual desde el marco: tanque redondo sin deflectores, rotor en carcasa redonda, todo lo que no gira es de
  revolución alrededor del eje.
* **Rotor congelado** con deflectores, o con un segundo rotor que no gira con la zona. La pala queda en un ángulo fijo: es la estimación
  habitual de primer orden, y el estado inicial de la malla deslizante (D6).

### Rodete sin mallar

`frame.body(forma)` devuelve una pieza de D1 en reposo en el marco: la forma no gira y su velocidad es `Ω × (x − c)`. Se añade con
`flow.addMovingBody`. Sirve para estudiar rodetes que no se quieren mallar, con la precisión de primer orden de la penalización
(`docs/fisicas/dominios_moviles.md`).

### Uso

```python
flow.setInertia(True)
frame = flow.addRotatingFrame(omega, (0.0, 0.0, 0.0))            # SRF; region=Shapes.cylinder(R, axis=2) para una zona MRF
flow.addBC_NoSlipEdges(tank.walls(mesh))                          # el tanque, quieto
flow.addBC_VelocityEdges(tank.impeller(mesh), frame.wall_velocity)  # la pala, girando
model.solve()
torque = flow.boundaryTorque(tank.impeller(mesh), (0, 0, 0))      # par del fluido sobre la pala
power = -torque[2] * omega
u_rel = frame.relative_velocity(model)                            # lo que se ve desde la pala
```

`flow.boundaryTorque(caras, centro)` es el par de las reacciones, igual que `boundaryForce`: en 2D, la componente z por unidad de
profundidad; en 3D, el vector.

## 2. Validación (`Test/test_rotating_frame.py`)

| Caso | Referencia | Resultado |
|---|---|---|
| Giro de sólido rígido en un disco cerrado (SRF) | `u = Ω × r`, `p = ρ Ω² r² / 2` | velocidad relativa 2.9e-4 → 4.4e-5, presión 7.9e-4 → 2.6e-4 (h = 0.08 → 0.04): el error de la presión P1, el mismo que en el marco inercial |
| Couette entre cilindros, Re = 50: marco inercial, zona MRF con el borde en mitad de la holgura, SRF | `u_θ = A r + B/r`, presión de `ρ u_θ²/r`, par exacto | los tres con el mismo error: velocidad 1.8e-3 → 4.4e-4, presión 1.7e-2 → 6e-3, par 1e-3 → 2e-4 (segundo orden). Sin `ρ Ω × u` el flujo no sería circular en el marco |
| Solución manufacturada con `Ω = 2` alrededor de un punto fuera del centro | errores de la misma solución en el marco inercial | P1: orden 2.2 en u, 1.5 en p; Taylor-Hood: orden 3.6 en u, 2.0 en p. Newton converge (tangente exacta) |
| Pala de dos aspas en un tanque redondo, SRF, Re = 4.5: sin mallar (`frame.body`) frente a mallada | par de la pala mallada | −2.9 % (h = 0.04) → −1.8 % (h = 0.02): el primer orden de la penalización |
| Correlaciones de potencia de tanques sin deflectores | Nagata (1956) frente a Kamei et al. (1995, 1996) | constantes laminares a menos del 8 %, curvas a menos del 35 % hasta el régimen turbulento |
| Tanque 3D con pala plana (T = H, d/T = 0.5, b/T = 0.2), SRF, Taylor-Hood, Re = 1 | Nagata 54.7, Kamei 56.8 | Np = 57.6 (§3) |
| Rechazos | | sin inercia, zonas que se solapan, marco de otra dimensión |

### Las correlaciones

`nagata_power_number` y `kamei_power_number` dan el número de potencia de una pala plana en un tanque sin deflectores, desde el régimen
laminar hasta el turbulento. Se tomaron de las tablas de Kato y colaboradores (J. Chem. Eng. Japan 2009 y 2012), que encuentran la de Kamei
más cercana a sus medidas.

* Los coeficientes de Nagata coinciden con el texto extraído de la tabla.
* En la de Kamei, la extracción del texto perdió las letras griegas. Su lugar (π, β, η, γ, θ) sigue la forma publicada, y se comprobó
  contra Nagata: las dos coinciden a menos del 8 % en laminar y del 3 % a Re = 10 para palas usuales. Es un ajuste independiente de datos
  del mismo tipo, así que la colocación es la buena.

## 3. Tanque agitado 3D: número de potencia

### El caso

Tanque de fondo plano con T = H y una pala plana de dos aspas: d/T = 0.5, b/T = 0.2, espesor 0.03 T, a media altura, sobre un eje que baja
desde la superficie. La superficie es plana (simetría). Todo el tanque está en el marco de la pala (SRF): es exacto porque el tanque es
redondo. Malla de `StirredTank.PaddleTank`, con tetraedros más finos junto a la pala. Las paredes de la pala y del eje tienen
`u = Ω × r`, y la potencia es la del par de las reacciones.

### Convergencia con la malla a Re = 1

Las correlaciones dan Np = 54.7 (Nagata) y 56.8 (Kamei).

| Discretización | Nodos | Np | Tiempo |
|---|---|---|---|
| P1 + PSPG, h = 0.02 T junto a la pala | 6 084 | 62.2 | 53 s |
| P1 + PSPG, h = 0.012 T | 18 676 | 59.6 | 306 s |
| Taylor-Hood, h = 0.03 T | 19 970 | 57.6 | 47 s |

P1 converge desde arriba. Taylor-Hood da con 13 000 tetraedros lo que P1 no alcanza con 100 000. El test usa la malla de Taylor-Hood y
comprueba que Np queda entre las dos correlaciones y su margen (−3 % de Nagata, +6 % de Kamei). El par transversal es el 0.2 % del axial.

### Curva de potencia (`examples/Example_Stirred_Tank_MRF.py`)

Tanque de laboratorio de 0.30 m, líquido de 1260 kg/m³ y 1 Pa·s (tipo glicerina), Taylor-Hood con 19 600 nodos. Cada Reynolds arranca
del anterior, de 1 a 2 minutos cada uno.

| Re | rpm | Np calculado | Nagata | Kamei |
|---|---|---|---|---|
| 1 | 2.1 | 57.6 | 54.7 | 56.8 |
| 3 | 6.3 | 20.0 | 19.8 | 19.9 |
| 10 | 21.2 | 7.19 | 7.54 | 7.38 |
| 30 | 63.5 | 4.37 | 4.01 | 4.27 |
| 100 | 212 | 3.15 | 2.70 | 3.40 |

* Entre Re = 1 y 30 el cálculo cae a menos del 3 % de Kamei, la correlación que sus autores encuentran más cercana a sus medidas.
* A Re = 100 las dos correlaciones se separan un 25 %, y el cálculo queda entre ellas.
* El ejemplo dibuja también:
  * el perfil de velocidad tangencial;
  * la circulación secundaria: la pala bombea hacia la pared y forma dos lazos, uno encima y otro debajo;
  * la presión en la superficie. A 212 rpm equivale a 26 mm de depresión del vórtice en 300 mm de líquido, con la pala a 120 mm de la
    superficie.

  Esa depresión es lo que se vigila al subir las rpm de un tanque sin deflectores: cuando el vórtice llega a la pala entra aire y la potencia
  cae. Por eso los tanques industriales llevan deflectores (rotor congelado aquí; transitorio en D6).

## 4. Límites

* Estacionario en el marco: no da el arranque, la interacción pala-deflector en el tiempo ni el desprendimiento periódico detrás de las
  aspas a Re alto. Eso es D6 (malla deslizante).
* Superficie libre plana (simetría). La depresión del vórtice se estima con la presión de la superficie, `Δh ≈ Δp / (ρ g)`, que vale
  mientras sea poco profunda frente a la altura del líquido. Para un vórtice profundo hace falta la superficie libre de
  `docs/fisicas/superficie_libre.md`.
* **Arranque del Newton a Re alto.** En el tanque 3D, Re = 100 desde el reposo no convergió en una hora. Partiendo de la solución de Re = 30
  escalada con las rpm converge en unos 2 minutos, y así lo hace el ejemplo. Suba el Reynolds por pasos.
* Flujo laminar. En régimen turbulento haría falta el modelo de `docs/fisicas/turbulencia.md`, con las correcciones de curvatura y
  rotación.
* Con piezas inmersas y con marcos, `FlowTerm` usa el camino de numpy: en 3D con P1 fino es lento (19k nodos: 5 min por Reynolds). Con
  Taylor-Hood la misma precisión cuesta menos.
