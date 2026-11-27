# Soplado: parison y membrana axisimétrica (`Parison`, `AxisymmetricMembrane`, `ViscoelasticMembrane`)

Fuente: `Source/Physics/Membrane.py`. Plan y etapas en [PLAN_SOPLADO.md](../PLAN_SOPLADO.md); esta página cubre las etapas S1 (inflado libre), S2 (molde con adherencia) S3 (fundido viscoelástico en el tiempo, gas y calor) y S4 (el parison: hinchamiento en el dado anular, descuelgue y paso a la membrana), S5 (la membrana 3D) y S6 (contracción y alabeo al expulsar, con la cristalización de la pared). No es una física de
`psc`: es un objeto propio, como `Mold` o `Elasticity`, que no pasa por `Model` ni por `System`.

## 1. Qué resuelve

El inflado de un parison con aire a presión. La pared es una **membrana**: delgada, sin rigidez a flexión, descrita por su meridiano en el plano
r–z. Cada punto del meridiano de referencia `(R, Z)`, con espesor `H`, pasa a `(r, z)`. Los estiramientos principales son

- meridiano: `λ₁ = |dx/dξ| / |dX/dξ|`;
- aro: `λ₂ = r / R`;
- espesor: `λ₃ = 1 / (λ₁ λ₂)`, por incompresibilidad, de modo que el espesor actual es `h = H λ₃`.

La energía almacenada y el volumen encerrado son

```
Π(x) = 2π ∫ W(λ₁, λ₂) H R dS,        V(x) = π ∫ r² dz,
```

con `W` la energía de deformación por unidad de volumen de referencia, en tensión plana. La presión hace el trabajo `p dV`, así que el equilibrio es
`dΠ/dx = p dV/dx`: es la carga seguidora de la presión, exacta, porque `dV/dx` es la normal por el área.

**El dato es el volumen, no la presión.** `V(x) = V_objetivo` es una ecuación más y `p` su multiplicador de Lagrange. Así el cálculo atraviesa el
máximo de presión de un inflado libre (una esfera, un tubo largo), donde con la presión impuesta no hay solución cercana y el Newton salta.

## 2. Cómo se usa

```python
from Source.Physics.Membrane import AxisymmetricMembrane, NeoHookean, MooneyRivlin, arc_meridian, line_meridian

R, Z, conn = arc_meridian(0.02, 0.0, np.pi, 16, order=2)       # esfera de 20 mm, polo sur a polo norte
m = AxisymmetricMembrane(R, Z, conn, H=1e-3, law=NeoHookean(1e6))
m.fix([0, len(R) - 1], 0, 0.0)                                  # polos sobre el eje (r = 0)
m.fix(0, 1)                                                     # polo sur fijo en z: sin traslación rígida
p = m.inflate(m.V0 * np.linspace(1.05, 3.0, 40) ** 3)           # presiones [Pa] en cada volumen
h = m.thickness()                                               # espesor en los nodos
s1, s2 = m.stresses()                                           # tensiones de Cauchy meridiana y de aro (puntos de Gauss)
```

- **Meridiano**: `meridian(puntos, order)` a partir de los nodos en orden; `arc_meridian` y `line_meridian` para arcos y rectas. Elementos line2 o
  line3 (el nodo medio entre los extremos).
- **Orientación**: el volumen de referencia debe salir positivo (z creciente a lo largo del meridiano con el interior hacia el eje); si no, se
  cambia el signo solo.
- **Volumen**: es el del sólido de revolución entre el meridiano, el eje y los planos horizontales por sus dos extremos. Es exacto para un meridiano
  cerrado sobre el eje (los dos extremos en r = 0) y para uno con los extremos sujetos en z (las tapas planas no trabajan).
- **Espesor**: `H` es un número o uno por nodo (para un parison con espesor programado).
- **Leyes**: `NeoHookean(mu)`, `MooneyRivlin(C1, C2)` o cualquier objeto con `W(l1, l2)` escrito con `jax.numpy`.
- **Sobre el eje**: los puntos de Gauss quedan dentro de los elementos, así que `R > 0` aunque un nodo esté en el eje. En los nodos del eje,
  `thickness()` usa el límite `dr/dR` del estiramiento de aro.

## 3. Numérica

Newton monolítico sobre el sistema orlado

```
[ K         −dV/dx ] [Δx]     [ dΠ/dx − p dV/dx ]
[ −dV/dxᵀ     0    ] [Δp] = − [ −(V − V_obj)    ],      K = d²Π/dx² − p d²V/dx²,
```

con gradientes y hessianas por elemento por diferenciación automática (JAX, `vmap` y `jit`) y *backtracking* que mantiene positivos los
estiramientos. `K` no es simétrica en general por la carga seguidora; se resuelve con `spsolve`. La tolerancia es relativa: la fuerza
interna frente a la mayor de `|dΠ/dx|` y `|p dV/dx|`, y el volumen frente al volumen objetivo. Cada `solve_volume` parte del estado anterior.

## 4. Validación (`Test/test_membrane.py`)

| Caso | Referencia exacta | Resultado |
|---|---|---|
| Tubo con todos los nodos fijos en z (deformación plana) | `p R₀ / (μH) = 1 − λ⁻⁴`, `h = H/λ` | a redondeo (p 9e-11), line2 y line3 |
| Esfera neo-Hookeana, λ de 1.05 a 3 | `p R₀ / (μH) = 2 (λ⁻¹ − λ⁻⁷)` | 8, 16 y 32 elementos: orden 2.00 (line2) y 4.00 (line3); 9.7e-8 con 32 line3 |
| Máximo de presión de la esfera | `λ = 7^(1/6) = 1.38309`, `p R₀ / (μH) = 1.23946` | 1.38311 y 1.23946 |
| Esfera de Mooney–Rivlin, C₂/C₁ = 0.1, hasta λ = 6 | `p = 4H/R₀ (C₁ (λ⁻¹ − λ⁻⁷) + C₂ (λ − λ⁻⁵))` (máximo y mínimo) | 1.5e-6 |
| Equilibrio local de la esfera a λ = 3 | Laplace `σ = p a / (2h)`; `σ₁ = σ₂`; `h = H/λ²` | 3e-6, 9e-6, 1.4e-5 (error de malla) |
| Material de la pared | `∫ 2π h r ds = ∫ 2π H R dS` | exacto (lo impone la incompresibilidad) |

## 5. Molde, adherencia y arrugas (S2)

```python
from Source.Physics.Membrane import MoldProfile, TensionField

mold = MoldProfile([(0.0, -Hc), (Rc, -Hc), (Rc, Hc), (0.0, Hc)])    # perfil del molde, con la cavidad a la izquierda
m = AxisymmetricMembrane(R, Z, conn, H, TensionField(NeoHookean(1e6)))
...
V, p, n_pegados = m.inflate_into(mold, V_end=0.98 * Vc, dV=0.1 * Vc)
m.stuck, m.stuck_volume                                            # qué nodos tocan el molde y con qué volumen lo tocaron
```

- **Molde** (`MoldProfile`): una polilínea rígida en r–z, ordenada como un meridiano, con la cavidad a la izquierda. `signed_distance` da la
  distancia con signo (positiva dentro de la cavidad) y el punto más cercano. El signo sale de la normal del segmento más cercano, o de la media
  de las normales de los dos segmentos si lo más cercano es un vértice; así es correcto para cualquier polilínea.
- **Adherencia**: el nodo que toca la pared se proyecta sobre ella y queda fijo hasta el final, que es la hipótesis habitual del soplado (el
  fundido caliente no desliza sobre el molde frío). Solo se comprueban los nodos: un elemento entre dos nodos pegados puede cortar una esquina
  convexa del molde.
- **Localización del contacto**: `inflate_into` sube el volumen en pasos de como mucho `dV`. Si un paso lleva nodos libres al otro lado de la
  pared, busca por *regula falsi* (Illinois) el volumen en el que la penetración máxima es cero (a `tol`, por defecto 1e-9 del tamaño del
  molde), siempre desde el último estado sin penetración, y pega los nodos que están a menos de `tol`. El orden de los contactos, que decide
  el espesor, no depende del tamaño del paso: con pasos tres veces mayores el espesor cambia en 1e-9 H.
- **Arrugas** (`TensionField(ley, residual=1e-4)`): una membrana no resiste compresión. Es la energía relajada de Pipkin:
  - con las dos tensiones positivas, la de la ley;
  - con una dirección arrugada, la del estado uniaxial en la otra, cuyo ancho natural es λ = λ_otra^(−1/2) para cualquier ley isótropa e
    incompresible;
  - con las dos flojas, cero;
  - en todos los casos se suma `residual` veces la energía original, para que la matriz no pierda la rigidez.

  La energía relajada es continua con sus primeras derivadas, pero las segundas saltan entre estados. Por eso Newton se globaliza con una
  búsqueda de línea sobre el lagrangiano aumentado de la restricción de volumen (la energía a volumen dado), y acepta también el paso que baja
  el residuo.
- **Sección plana** (`plane=True`, con `sign=±1` si la referencia no encierra área): una lámina en deformación plana (λ₂ = 1, energía y área
  por unidad de profundidad). Sirve para el termoformado, para secciones de envases planos y para la referencia exacta de abajo.

### Validación de S2

| Caso | Referencia | Resultado |
|---|---|---|
| Lámina de 100 × 1 mm en deformación plana soplada en una caja de 25 mm de fondo | exacta: en deformación plana la parte libre tiene tensión uniforme, luego estiramiento uniforme, y es un arco de circunferencia. Una fase con el arco tangente al fondo y otra con el arco tangente al fondo y a la pared; el material que se pega en un frente que avanza dz tiene la longitud de referencia dz/λ | p del primer contacto 2.6e-5; espesor lejos de las esquinas 7.2e-3, 2.3e-3 y 1.2e-3 con 32, 64 y 128 elementos (mediana 1.6e-4); en las esquinas, donde h → 0 como ρ^(1−4/π), hasta 4.6e-2 |
| Esfera en un molde esférico concéntrico, λ = 2.5 | contacto a la vez, a la presión de la esfera libre; h = H/λ² | contactos dentro de 2.6e-6 del volumen; p 2.4e-6; h 8e-6 |
| Esfera en un cilindro de 2R₀ × 5R₀, hasta el 98 % | el ecuador toca primero, a λ = 2 (h = H/4) | ecuador 4.8e-3, 1.2e-3 y 2.9e-4 de H/4; polos 0.15661, 0.15382 y 0.15311 H (orden 1.98); pasos de volumen 0.1 frente a 0.03: 3e-10 H |
| Arrugas | tubo con z fija desinflado: los dos estiramientos < 1, sin tensión | p = `residual` × p neo-Hookeana, a 1e-9 |

## 6. Fundido viscoelástico, tiempo, gas y calor (S3)

```python
from Source.Physics.Membrane import ViscoelasticMembrane, ViscoelasticLaw, GasSupply, WallThermal
from Source.Physics.Rheology import arrhenius_shift

law = ViscoelasticLaw(G=[8e4, 2e4], lam=[0.1, 1.0], eta_s=1e3, alpha=0.0,          # modos (Pa, s), solvente (Pa s), Giesekus (0: Maxwell)
                      shift=arrhenius_shift(3000.0, 200.0), T_noflow=None)
m = ViscoelasticMembrane(R, Z, conn, H, law, layers=10)
m.fix([0, len(R) - 1])
th = WallThermal(m, T0=200.0, rho=950.0, cp=2200.0, k=0.4, cells=10, h_inside=20.0, T_inside=25.0,
                 h_outside=10.0, T_outside=25.0, h_contact=2000.0, T_mold=20.0)
t, V, p, n = m.blow(4.0, 2e-3, pressure=lambda t: 2e5 * min(t / 0.05, 1.0), mold=mold, thermal=th)
# o volume=lambda t: ..., o gas=GasSupply(p_line=6e5, C=1e-6, T_gas=25.0, V_dead=1e-5)
m.stuck_time, th.T, th.mean(), m.stresses()
```

- **Ley** (`ViscoelasticLaw`). En una membrana axisimétrica no hay cortadura: el meridiano, el aro y el espesor son direcciones principales
  en todo momento, así que la conformación de cada modo es diagonal en esos ejes. Con D_i = d ln λ_i/dt:
  `dc_i/dt = 2 D_i c_i − ((c_i − 1) + α (c_i − 1)²)/(a_T λ)`, y la tensión de la pared es
  `σ_i = Σ G (c_i − c_3) + 2 a_T η_s (D_i − D_3)`. σ₃ = 0 elimina la presión.
- **Paso de tiempo**: el estiramiento afín exacto del paso (b = r² c) seguido de Euler implícito de la relajación, una ecuación de segundo
  grado con raíz positiva. c se mantiene positiva con cualquier paso. El esquema es de primer orden en el tiempo.
- **Límite elástico**: con λ → ∞ y η_s = 0, c_i = λ_i² y la pared es neo-Hookeana con μ = G (comprobado a 6e-10).
- **Fuerzas**: el trabajo virtual de las tensiones de Cauchy (la media de las capas). Su tangente sale por JAX a través de la actualización
  de la conformación; no es simétrica en general.
- **Mandos** de `blow`, exactamente uno:
  - `pressure(t)`: presión manométrica impuesta;
  - `volume(t)`: volumen impuesto, con la presión como multiplicador;
  - `gas=GasSupply(p_line, C, T_gas, V_dead)`: gas ideal alimentado por una restricción, con (p + p_atm)(V + V_dead) = N R T y
    dN/dt = C (p_line − p); la presión es una incógnita más del sistema orlado.
- **Contacto en el tiempo**: un paso que lleva nodos al otro lado de la pared se acorta por *regula falsi* hasta el instante del contacto,
  siempre desde el estado del comienzo del paso. `stuck_time` guarda cuándo tocó cada nodo.
- **Calor** (`WallThermal`): una columna de `cells` capas iguales en cada nodo, desde la cara interior (aire de soplado) hasta la exterior
  (aire o molde). Es lagrangiana: cada capa conserva su material y su temperatura cuando la pared adelgaza. Conducción por Euler implícito en
  el espesor actual, y conductancias de cara 1/(1/h + (h/m)/(2k)). Con `layers` igual a `cells`, cada capa de cada punto de Gauss tiene su
  temperatura y su a_T; con una capa, se usa la media. El acoplamiento es secuencial: el calor avanza después de cada paso mecánico. Cuando
  toda la pared está en el molde, `blow` sigue enfriando (y relajando en su sitio) hasta `t_end`, lo que da el tiempo hasta desmoldar.
- **Solidificación**: solo una temperatura de no flujo (`T_noflow`). Por debajo, a_T vale `frozen` (1e12) y la capa deja de relajar y de fluir.
  La cinética de cristalización no está acoplada.

### Validación de S3

| Caso | Referencia | Resultado |
|---|---|---|
| Esfera de Maxwell y de Giesekus (α = 0.3) con solvente, rampa de presión a 4 kPa | EDO de la esfera (λ, c, c₃) con `solve_ivp` (Radau, 1e-11) | error de λ con dt 0.04, 0.02, 0.01 s: 4.2e-2, 1.9e-2, 9.0e-3 (orden 1.07–1.17) |
| Límite elástico (λ = 1e12 s, sin solvente) por volumen pasando el máximo | `AxisymmetricMembrane` neo-Hookeana | 6e-10 |
| Gas de la línea a 4 kPa con restricción y volumen muerto | EDO de la esfera con los moles N | λ 3.3e-4 y p 1.8e-3 con dt 0.01 (la mitad que con 0.02) |
| Columna de 1 mm entre el aire de soplado y el molde, 3 s | 400 celdas por líneas de método (`solve_ivp`) | 0.76, 0.20 y 0.06 °C con 5, 10 y 20 celdas; balance de energía 6e-16 |
| Tubo sujeto en los dos extremos soplado a 0.2 MPa (el caso que S2 no sigue) | todo en el molde, material, paso de tiempo | primer contacto en el centro; espesor del centro 0.38557 y 0.38661 H con dt 2 y 1 ms |
| El mismo tubo con calor (Arrhenius, 10 capas), 4 s | columna sola del espesor del centro desde su contacto | 38.15 frente a 38.16 °C; los extremos sujetos siguen a 193.5 °C |

## 7. El parison (S4)

```python
from Source.Pre_processing.AnnularDie import annular_die_mesh, annular_poiseuille
from Source.Physics.FreeSurface import AnnularFreeSurface
from Source.Physics.Parison import Parison

# 1. hinchamiento en el dado anular (cualquier fluido del código; aquí, la malla y las dos superficies)
mesh = annular_die_mesh(Ri, Ro, L1, L2, lip=0.05 * gap, far=0.3 * gap)
...                                                          # Model axisimétrico con ff: entrada, paredes, salida
surf = AnnularFreeSurface(model, mesh.boundary_edges('inner_surface'), mesh.boundary_edges('outer_surface'), lip=0.0)
surf.solve()
B_h, B_out, B_in, B_r = surf.swell()                         # espesor, diámetros exterior e interior, radio medio

# 2. extrusión con el hueco programado y descuelgue
p = Parison(R_die, gap=lambda t: ..., Q=4e-6, law=law, rho=750.0, swell=(B_r, B_h))
p.extrude(t_close, dt=0.01)                                  # p.z(), p.radius(), p.thickness(), p.lam, p.c

# 3. paso a la membrana y soplado
m = p.to_membrane(40, 2)
m.fix([0, m.n - 1])                                          # pellizco abajo, pin de soplado arriba
m.blow(...)
```

- **Hinchamiento** (`AnnularFreeSurface`): el método de la línea de corriente de `FreeSurface` con dos superficies libres. Cada una sale de su
  borde por la línea de corriente dr/dz = u_r/u_z, y los nodos aguas abajo conservan su fracción del hueco. Da cuatro hinchamientos: el del
  espesor, el del diámetro exterior, el del interior y el del radio medio. El anillo no es simétrico respecto a su radio medio: con flujo
  newtoniano, el radio medio se desplaza hacia fuera unos 0.3–0.4 semihuecos, sin referencia con la que compararlo.
- **Descuelgue** (`Parison`): el material sale en rebanadas, una por paso, con la sección que deja el hinchamiento
  (A₀ = 2π B_r R_dado · B_h hueco(t)). Cada rebanada soporta el peso de las anteriores (las que cuelgan debajo) más la mitad del suyo. Se estira
  en extensión uniaxial con la `ViscoelasticLaw` de la membrana, con razones (r, r^−1/2, r^−1/2); el radio y el espesor bajan como λ^−1/2.
  Con un fundido newtoniano, cada rebanada tiene la solución exacta λ = 1/(1 − F(t − t₀)/(3ηA₀)) (viscosidad de Trouton 3η), y el parison se
  rompe cuando K t²/4 = 1. Esa rotura la detecta `extrude` con un error.
- **Programación del espesor**: `gap(t)` y `Q(t)` son funciones del tiempo. Cada rebanada guarda su instante de salida (`born`).
- **Paso a la membrana** (`to_membrane`): el meridiano va del extremo de abajo (el material más viejo) hasta el dado, con elementos de igual
  longitud a lo largo de la pared. La altura sale de la longitud de arco y del cambio de radio, porque las rebanadas miden su largo a lo largo
  de la pared. Radio y espesor se interpolan de las rebanadas, y cada punto de Gauss recibe la conformación de su rebanada: el fundido recuerda
  el descuelgue al soplarse.

### Validación de S4 (`Test/test_parison.py`)

| Caso | Referencia | Resultado |
|---|---|---|
| Flujo tapón en dado anular sin rozamiento | sin hinchamiento | 3e-15 |
| Anillos delgados (hueco 2) de radio medio 21, 41 y 81 | ranura plana de semialtura 1 con el mismo refinado (1.19442) | espesor 1.18323, 1.18848 y 1.19227; la diferencia baja con R |
| Ri/Ro = 2/3 con el extrudado de 20 y de 40 | independencia del dominio | espesor 1.16603, diámetro exterior 1.06956; diferencia 2.5e-4 |
| Descuelgue newtoniano a 4 s | λ = 1/(1 − Kτ(t − τ)) y su integral para la longitud | λ: 1.6e-3, 7.8e-4 y 3.9e-4 con dt 0.04, 0.02 y 0.01 s (orden 1); volumen a redondeo |
| Rotura del parison | K t²/4 = 1 | aguanta a 0.95 de ese tiempo (λ máximo 10.6) y se rompe antes de 1.05 |
| Límite elástico y Maxwell rápido | equilibrio de cada rebanada; el newtoniano | 5e-12; 1.2e-5 |
| Hueco programado, paso a la membrana | secciones de salida; volumen | exactas; volumen de la membrana < 1e-4 |
| Parison programado soplado en un cilindro | todo en el molde | material a redondeo |

Cuaderno con la cadena completa: `examples/Ejemplo_Extrusion_Soplado.ipynb`, con la animación del soplado (`examples/soplado_botella.gif`) y una corrección iterativa de la programación del espesor: 9 puntos del hueco, cada uno corregido hacia el espesor medio con el espesor final del material que salió cerca de él (`parison_time`), y el molde fijo pellizcando a su altura (`to_membrane(bottom=...)`). La variación del espesor baja de 0.41 a 0.08 con la misma masa; las vueltas que acaban en pliegue se recuperan volviendo a mitad de camino. `ViscoelasticMembrane(..., wrinkle=eps)` cambia cada tensión
de pared por (s + √(s² + ε²))/2 − ε/2: una pared sin compresión, suave para Newton. Con ε del orden del 1 % de las tensiones del
soplado, la botella del cuaderno se sopla entera; sin él, las zonas comprimidas junto al fondo se pliegan y Newton no converge.

## 8. Membrana 3D (S5, en parte)

```python
from Source.Physics.Membrane3D import Membrane3D, MoldSurface
from Source.Pre_processing.MembraneMesh import revolve, octant_sphere, rectangle, merge

X, T = revolve(R, Z, n_theta=8, order=2, theta0=0.0, theta1=np.pi / 2)     # un cuarto de tubo, triángulos de 6 nodos
m = Membrane3D(X, T, H, law, layers=1, wrinkle=1e4)
m.fix_where(lambda x, y, z: np.abs(y) < 1e-12, 1, 0.0)                    # planos de simetría
m.fix_where(lambda x, y, z: np.abs(x) < 1e-12, 0, 0.0)
mold = MoldSurface(points, triangles)                                       # normales hacia la cavidad (flip=True si no)
m.blow(t_end, dt, pressure=..., mold=mold, thermal=WallThermal(m, ...))
```

- **Cinemática:** lagrangiana total sobre triángulos en el espacio. En cada punto de Gauss, la base de la referencia da un marco ortonormal
  del plano tangente, F = [g₁ g₂] J₀⁻¹ (3 × 2) y C = FᵀF (2 × 2). El espesor es h = H/√det C.
- **Fundido:** la conformación de cada modo se lleva a la referencia, A = F⁻¹cF⁻ᵀ y A₃₃ = c₃₃/λ₃². Así la derivada convectiva superior es
  una derivada temporal y vale con cortadura, no solo en ejes principales:
  - Maxwell: dA/dt = −(A − C⁻¹)/(a_T λ), y Euler implícito es explícito: A = (Aₙ + kC⁻¹)/(1 + k);
  - Giesekus: el término cuadrático vuelve a la referencia como (A − C⁻¹)C(A − C⁻¹), y la ecuación del paso se resuelve en forma cerrada a
    través de C^½.

  La tensión es S = Σ G (A − c₃₃C⁻¹) más el solvente. Con A congelada, S = G(I − C⁻¹/det C), la neo-Hookeana.
- **Arrugas** (`wrinkle=ε`): la misma suavización que en axisimétrico, sobre los valores principales de la tensión de Cauchy (los de S C). Se
  aplica como S ← a C⁻¹ + b S. En 3D hace falta: el frente de contacto se pega nodo a nodo y comprime los elementos a medio pegar.
- **Volumen:** ½∫(x nₓ + y n_y) dA. No recibe nada de las tapas planas normales a z (pin de soplado, mordazas) ni de los planos de simetría
  x = 0 e y = 0.
- **Molde** (`MoldSurface`): triángulos con la normal hacia la cavidad. El punto más cercano es exacto: una cota con los k centroides más
  próximos y después todos los triángulos cuya esfera envolvente pueda bajar de ella. Una búsqueda solo por centroides falla con triángulos
  alargados.
- **Mallas** (`MembraneMesh`): `revolve` (un meridiano revuelto, la vuelta entera o un sector), `octant_sphere`, `rectangle` y `merge`.

### Validación de S5 (`Test/test_membrane3d.py`)

| Caso | Referencia | Resultado |
|---|---|---|
| Octante de esfera, límite elástico, λ de 1.05 a 3 | 2μH/R₀ (λ⁻¹ − λ⁻⁷) | 4.2e-2, 1.1e-2, 2.7e-3 con triángulos de 3 nodos; 6.0e-4, 4.1e-5, 2.6e-6 con los de 6 (órdenes 2.0 y 3.9) |
| Esfera viscoelástica, Maxwell y Giesekus | EDO de la esfera | 1.05e-2 con dt 0.01 s, la mitad que con 0.02 (igual que el axisimétrico) |
| Tubo en deformación plana en un prisma cuadrado | adherencia exacta: h = H (R₀/ρ)(ρ/a)^(4/π) | lejos de las esquinas 9.8e-3, 2.4e-3, 7.3e-4 con 8, 16, 32 elementos |
| Esfera en una esfera de facetas | contacto a la presión de la esfera libre; h = H/λ² | p 5e-4; espesor 2.8e-3 |
| Esfera viscoelástica en un cilindro | el mismo caso axisimétrico | mediana 1.2e-2; ecuador 1.6e-2 y polo 1.5e-2 (0.13 % y 0.3 % con 4 veces más nodos) |
| Tubo sujeto en los dos extremos, 10 × 2 elementos | el mismo caso axisimétrico | 70 % central 2.6e-2 (1.4e-2 con 20 × 4), simétrico alrededor; junto a las mordazas 9 % (la pared se tiende comprimida sobre las tapas, y en 3D puede arrugarse) |
| Pellizco y soplado del tubo (10 × 2 elementos) | costura, redondez, simetría | costura exacta; anillo a 40 mm redondo a 2.7 % al cerrar; todo en el molde; a 25 mm, 7.9 % más grueso a lo largo de la costura que a través; a 50 mm, simétrico (0.15 %) |
| Parison a 3D | el paso axisimétrico | material 1.6e-6; conformación 4e-7 |

- **Parison a 3D** (`Parison.to_membrane3d(n, n_theta, order, theta0, theta1)`): el mismo paso que `to_membrane`, revuelto. Cada punto de
  Gauss recibe la conformación de su rebanada (axial a lo largo del meridiano, aro, espesor), con `Membrane3D.set_conformation`.
- **VTK:** `Membrane3D.write_vtu(ruta, campo=...)` escribe la superficie actual con el espesor, el contacto y la temperatura.
- **Coste:** casi todo era la distancia al molde. `MoldSurface` parte los triángulos largos (`max_edge`), busca vectorizada con una vía rápida
  exacta y solo calcula la distancia exacta cerca de la pared (`exact_within`). El octante de 561 nodos tarda unos 2 min.
- **Ojo con los moldes:** una superficie con un agujero donde la membrana llega (una tapa revuelta que no toca el eje) hace saltar la distancia
  al cruzarla, y el contacto se localiza mal. Los moldes deben ser cerrados donde la pared vaya a tocarlos.

- **Pasos de Newton:** un paso se rechaza si algún triángulo se pliega dentro del paso, es decir, si su normal cambia de lado respecto a la
  del comienzo del paso. No se compara con la referencia, porque la pared puede girar 90° o más durante el soplado (junto a las mordazas se
  tiende sobre las tapas). Compararla con la referencia paraba Newton en el tubo sujeto.
- **Arrugas:** `wrinkle` no hace falta en los casos validados (la esfera en el cilindro da lo mismo con y sin él).

- **Cierre del molde y pellizco** (`prescribe(nodos, trayectoria)`, válido también en axisimétrico): los nodos siguen una trayectoria
  impuesta en el tiempo durante `blow`. Para el pellizco, el anillo de abajo se lleva a la costura: el cuarto de circunferencia se tiende sobre
  y = 0 con su longitud, x = R(π/2 − θ). El tubo queda cerrado por la costura. Hace falta **aire de soporte** durante el cierre: una membrana
  no tiene rigidez a flexión, y aplanar un cilindro no la estira, así que sin presión todo el tubo se aplana hasta arriba. Con 5 kPa el
  aplanamiento queda abajo.

- **Ejemplo completo en 3D:** la sección 9 del cuaderno sopla el parison corregido en la botella con pellizco y lo anima (`examples/soplado_botella_3d.gif`). Se detiene con la última bolsa en las orejas de la costura, donde la pared se dobla y una membrana no puede representar el material amontonado.

### Pendiente

- **La soldadura de la costura** como una franja aplastada por las cuchillas del molde (aquí es una línea).

## 9. Contracción y alabeo al expulsar (S6)

```python
from Source.Physics.WallWarpage import WallWarpage, WallWarpage3D, record, cool_in_air

thermal = WallThermal(m, 200.0, 950.0, hdpe.Cp, hdpe.k, cells=8, ..., kinetics=hdpe.kinetics, latent=hdpe.latent)   # cristaliza cada celda
snaps = []
m.blow(6.0, 2e-3, ..., thermal=thermal, on_step=lambda mb: snaps.append(record(mb, thermal)))   # instantáneas en el molde
snaps += cool_in_air(thermal, 30.0, 0.05, every=20, t0=m.t)                                     # y al aire, ya expulsada

w = WallWarpage(m, n_theta=4, layers=3, E=1e9, nu=0.4)  # m axisimétrica de orden 2; WallWarpage3D(m3, layers) para una Membrane3D de tri6
w.set_orientation(0.05)                                 # el 5 % de la orientación congelada se recupera
u = w.history(snaps, hdpe.pvt, T_solid=125.0, X_solid=0.3)   # tensiones desde que solidifica cada capa, con el molde sujetando
ur, uz = w.midsurface(); hoop, axial = w.hoop_axial(); s, vm = w.stresses()

w.set_temperature(thermal.T); w.set_crystallinity(thermal.X); u = w.solve(hdpe.pvt)   # o la pared sin tensión al expulsar
```

- **Sólido de la pared:** el meridiano revuelto en un cuarto (n_theta elementos) y empujado ±h/2 por su normal, con el espesor de cada nodo.
  Son hexaedros de 27 nodos: una caja de `generate3DMesh` cuyos nodos se llevan a la pared, así la conectividad de gmsh viene hecha. Los nodos a
  lo largo del meridiano son los de la membrana. Apoyos: los planos de simetría x = 0 e y = 0 y, si el molde no sujeta la pieza, un nodo fijo
  en z.
- **Pared 3D (`WallWarpage3D`):** cada triángulo de 6 nodos de una `Membrane3D`, empujado por la normal de sus nodos, es una cuña de 18 nodos por
  capa, partida en tres tet10. La diagonal de cada cara cuadrilátera va de la base de su vértice de menor número a la tapa del otro, así las
  cuñas vecinas casan, y todos los nodos medios de los tetraedros son nodos de la cuña. Los planos de simetría se buscan en la malla (la normal
  de sus nodos se proyecta en el plano). Los modos rígidos que dejan libres los apoyos se sujetan con multiplicadores de Lagrange.
- **Contracción por volumen:** cada capa cambia de tamaño, igual en todas las direcciones, con su volumen específico a presión ambiente: la
  temperatura, y la cristalinidad relativa X si se conoce (`TaitPVT.specific_volume_crystallinity`: (1 − X) v_fundido + X v_sólido). La
  deformación entre dos estados es la diferencia de ln(v)/3.
- **Cristalización en la pared:** `WallThermal(..., kinetics=NakamuraHoffman, latent=ΔH)` lleva en cada celda el tiempo de Nakamura
  (dτ = K(T) dt con la temperatura del principio del paso) y X = 1 − exp(−τⁿ), y suelta el calor latente ρ ΔH dX/dt como fuente (explícita:
  va un paso por detrás).
- **Orientación:** la conformación del fundido (meridiano, aro y espesor en el axisimétrico; c = F A Fᵀ + c₃₃ n n en 3D) queda congelada; una
  fracción `recovery` de su deformación elástica vuelve al relajar la pieza, ε = −recovery dev(L) con L = Σ G_m ln(c_m)/(2 Σ G_m). Conserva el
  volumen. `recovery` depende del material y de lo que pasa después de expulsar: hay que ajustarlo con contracciones medidas.
- **Dos hipótesis:**
  - `solve()`: la pared sin tensión al expulsar, como `Warpage.py`; cada capa va de su estado al expulsar al de la sala de una vez.
  - `history()`: elasticidad lineal incremental sobre las instantáneas. Una capa es sólida desde que su temperatura baja de `T_solid` (o su
    cristalinidad pasa de `X_solid`); fundida, tiene un módulo `E_melt` E (1e-6) y ninguna deformación propia. La cara del molde está sujeta
    donde el nodo de la membrana está pegado o sujeto (el pellizco y el pin de soplado son parte del molde) hasta la expulsión; después se
    suelta, y la tensión que sujetaba el molde se vuelve alabeo. Cada capa nace sin tensión. Al final la pieza libre se enfría a la
    temperatura de la sala y recupera la orientación.

### Validación de S6 (`Test/test_wall_warpage.py`)

| Caso | Referencia | Resultado |
|---|---|---|
| Temperatura uniforme | u = ε x, sin tensión | 1e-10 y 2e-11 |
| Cilindro largo (R = 20 mm, h = 1 mm) con la temperatura lineal a través de la pared | flexión impedida en las dos direcciones: σ = E(ε̄ − ε(z))/(1 − ν), ±E α ΔT/(2(1 − ν)) en las caras | aro 0.84 % y axial 0.97 % a media longitud; radio medio 0.76 % |
| Tubo soplado con calor y expulsado a los 4 s | simetría; el radio entre las contracciones de sus capas | simétrico a 1e-11 |
| Columna adiabática con la cinética del PEAD a 115 °C | X = 1 − exp(−(K t)ⁿ); con calor latente, T − T₀ = ΔH X / c_p | 7e-16 y 2e-15 |
| Pared con la misma conformación (4, ½, ½) y recuperación 0.3 | −0.3 dev(ln c/2), compatible: sin tensión | 2e-11 y 1e-11 |
| Todas las capas sólidas desde el principio, el molde sujeta la mitad del enfriamiento | la solución libre (la elasticidad lineal no recuerda el camino) | 1e-10 |
| La pared del cilindro enfriada desde el molde (T = 170 − 20 ζ − 60 t (½ + ζ)), sólida bajo 120 °C, expulsada a 0.8 s | la pared delgada por capas en 1D con los mismos puntos de Gauss y pesos (en el molde sin deformación en el plano, después uniforme sin fuerza neta) | aro y axial 2.3 % de E α (T_s − T_sala)/(1 − ν), radio 0.5 %; el resto es del orden de h/R (con R/h = 200 baja a 1.7 %) |
| Tubo de PEAD soplado, 3 s en el molde y 20 s al aire, sólido con X > 0.3 | simetría; contracción de unos pocos por ciento; la orientación de aro añade contracción de aro | aro 3.6 % y axial 3.9 % en la pared lateral; con el 5 % de la orientación, aro 4.4 % y axial 3.9 % |
| 3D: octante de esfera (R = 50 mm, h = 1 mm), contracción uniforme, planos x, y, z | u = ε x sin tensión | 1e-11 y 2e-11 |
| 3D: lámina plana sin planos de simetría, fundido estirado a 30° | la deformación −0.3 dev(ln c/2) en ese marco, cortantes incluidos | 1e-12; la historia sujeta y soltada frente a la libre 1e-9 |
| 3D: el cilindro largo en un cuarto de tet10 | el axisimétrico de hex27 y la flexión impedida | radio 2e-5 (dispersión alrededor 0.5 %); aro 1.8 % y axial 1.9 % |

### Límites de S6

- Un solo módulo para el sólido, sin depender de la temperatura ni de la cristalinidad, y sin fluencia después de expulsar.
- Una región fundida pegada a una piel sólida delgada se mueve sin rigidez: su desplazamiento no significa nada. Ocurre si la pieza no está
  sujeta mientras solidifica. Hay que sujetarla con el molde (`record` incluye los nodos sujetos) o usar `X_solid`.
- La recuperación de la orientación es un parámetro, no un modelo de la relajación tras expulsar.
- El PEAD de `Source/data/materials/PEAD_soplado.json` es de valores típicos, no un grado medido.

## 10. Límites

- **Saltos** (*snap-through*). Una parte de la pared que pasa su máximo de presión sin un equilibrio cercano no se puede seguir de forma
  cuasi-estática. Ejemplo: un tubo sujeto por los dos extremos y soplado en un cilindro. Primero se forma un abultamiento local en el centro,
  que toca el molde; después, los cuellos junto a las mordazas saltan hacia fuera. `inflate_into` reduce el paso hasta `min_fraction` de `dV` y
  se detiene con un error. Se probó un camino viscoso en pseudotiempo, pero no llegaba a un equilibrio y se retiró. La ley viscoelástica
  (`ViscoelasticMembrane.blow`) da escala de tiempo al salto y sopla ese tubo entero.
- S3 es de primer orden en el tiempo. La cristalización de `WallThermal` (S6) no cambia la ley del fundido (solo `T_noflow` la congela), ni hay calentamiento viscoso; el molde está a
  temperatura fija (sin acoplar a `Mold.py`), y `TensionField` no está disponible con la ley viscoelástica.
- Un estado de referencia plano (una lámina) no tiene rigidez transversal: hay que partir de un abombamiento pequeño (ver la prueba de la caja).
- Sin inercia: el inflado es cuasi-estático (con la ley viscoelástica, la escala de tiempo es la del fundido).
- Parison: el hinchamiento anular no tiene una referencia publicada contrastada. Se aplica de golpe a la salida, sin acoplarlo al
  descuelgue ni al hueco programado (B_h es constante). El parison cuelga isotermo, salvo `T_of_age`. El pellizco del fondo es un extremo sujeto.
