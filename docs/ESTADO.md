# Estado del proyecto, validación y próximos pasos

Última actualización: 2026-11-09. Rama de trabajo: `test-branch`.

## 1. Qué está validado

| Capacidad | Cómo se valida | Archivo de prueba | Resultado |
|---|---|---|---|
| 1D lineal, Dirichlet | perfil lineal exacto | `Test/test_analytic.py` | pasa |
| 1D lineal, Newton en extremo | solución exacta con convección en un extremo | `Test/test_analytic.py` | pasa |
| 1D CG + iLU | igual que el caso lineal | `Test/test_analytic.py` | pasa |
| Radiación (unidades) | h(T)(T - T_ext) = εσ(T⁴ - T_ext⁴) | `Test/test_analytic.py` | pasa |
| Calor vectorizado | A, b, M, R, J, transitorio y Newton frente a valores de referencia (obtenidos cuando coincidían con la ruta por elemento) y J frente a diferencias finitas | `Test/test_vectorized.py` | pasa (6) |
| Newton (radiación) | valor de referencia y punto inicial malo | `Test/test_solvers.py` | pasa |
| Transitorio θ-método | decaimiento analítico sin(πx)·exp(-π²t) | `Test/test_solvers.py` | pasa (error 1.6e-3 Euler dt=1e-3; 4.9e-4 CN dt=1e-2) |
| 2D topología y orientación | 12 nodos, 6 elementos, 10 aristas de contorno | `Test/test_2d_poisson.py` | pasa |
| 2D parche lineal (Dirichlet) | T = 2x + 3y + 1 exacto | `Test/test_2d_poisson.py` | pasa (error < 1e-10) |
| 2D Neumann en arista | T = 2x + 1 exacto | `Test/test_2d_poisson.py` | pasa |
| 2D Newton en arista | T = 2x + 1 exacto | `Test/test_2d_poisson.py` | pasa |
| 2D convergencia (fuente) | Poisson con sin·sin, mallas 4 a 32 | `Test/test_2d_poisson.py`, `Example_2D_Poisson.py` | orden 2.00 |
| 2D convección = 1D | flujo en x con Dirichlet izquierda/derecha no depende de y | `Test/test_2d_poisson.py` | pasa (1e-9) |
| Base: elementos, facetas, normales, DOF, operadores | partición de la unidad, áreas, normales salientes, matrices 1D conocidas | `Test/test_foundation.py` | pasa (11) |
| Leyes puntuales | derivadas frente a diferencias finitas; se compilan una sola vez | `Test/test_foundation.py` | pasa |
| Especies: difusión + reacción de primer orden | `c = sinh(m(L-x))/sinh(mL)`, mallas 8 a 64 | `Test/test_species.py` | orden 2.00 |
| Especies: convección-difusión-reacción | exponenciales exactas, Pe moderado | `Test/test_species.py` | error < 5e-4 |
| Especies: A + B → C (segundo orden) | `A + C` y `B + C` deben ser lineales (estequiometría, acoplo, Newton) | `Test/test_species.py` | pasa (1e-7) |
| Especies: jacobiano con derivadas cruzadas | 3 especies, 2 reacciones, convección, frente a diferencias finitas | `Test/test_species.py` | pasa |
| Especies: transitorio | decaimiento de sin(πx) con difusividades distintas | `Test/test_species.py` | pasa (< 2e-3) |
| Especies 2D: reacción no lineal manufacturada | `c = 1 + sin·sin`, `k c²`, mallas 4 a 16 | `Test/test_species.py` | orden 2.0 |
| Especies 2D: flujo y transferencia en aristas | campo lineal exacto | `Test/test_species.py` | pasa (1e-10) |
| 2D no lineal: radiación | solución independiente de y = solución 1D en los mismos nodos | `Test/test_nonlinear_transient.py` | pasa (1e-8) |
| 2D no lineal: balance de energía | calor que entra por el borde fijo = calor radiado (cuadratura de faceta) | `Test/test_nonlinear_transient.py` | pasa (1e-6) |
| 2D no lineal: jacobiano y Newton | radiación + `h(T)` en otra arista frente a diferencias finitas; punto inicial malo (400 C) | `Test/test_nonlinear_transient.py` | pasa |
| 2D transitorio: decaimiento | `exp(-2π²αt) sin(πx) sin(πy)` con Euler y Crank-Nicolson | `Test/test_nonlinear_transient.py` | pasa |
| 2D transitorio: orden temporal | autoconvergencia en una malla | `Test/test_nonlinear_transient.py` | Euler 1.0, Crank-Nicolson 2.0 |
| 2D transitorio: conservación | `sum(M ΔT) = -q L t` exacto para θ = 1 y 0.5 | `Test/test_nonlinear_transient.py` | pasa (1e-9) |
| 2D transitorio no lineal: límite de tiempo largo | tiende a la solución estacionaria de Newton | `Test/test_nonlinear_transient.py` | pasa (1e-4) |
| k(T) estacionario 1D | solución exacta de Kirchhoff (`T + βT²/2` lineal) | `Test/test_nonlinear_diffusion.py` | exacta a 1e-9 en los nodos |
| k(T) 2D | y-independiente = 1D; manufacturada con `k = 1 + T²` | `Test/test_nonlinear_diffusion.py` | pasa; orden 2.00 |
| k(T) jacobiano | k(T) + convección vectorial + radiación frente a diferencias finitas | `Test/test_nonlinear_diffusion.py` | pasa |
| k(T) transitorio | conservación exacta de energía y límite estacionario | `Test/test_nonlinear_diffusion.py` | pasa |
| Calor + especies: reactor adiabático | `T`, `A`, `C` uniformes frente a `scipy.integrate.solve_ivp` | `Test/test_coupling.py` | orden temporal 2.00 (Crank-Nicolson), ~1.1 (Euler) |
| Calor + especies: conservación | `rho Cp T + Q A` y `A + C` constantes en el sistema discreto, θ = 1 y 0.5 | `Test/test_coupling.py` | pasa (1e-8) |
| Calor + especies: invariantes estacionarios | `k T - Q D C` y `k T + Q D A` lineales con la solución de Newton | `Test/test_coupling.py` | pasa (1e-8) |
| Calor + especies: 2D = 1D, jacobiano cruzado | datos independientes de y; J frente a diferencias finitas con bloques T-especie | `Test/test_coupling.py` | pasa |
| Composición de físicas | delegación, errores por física o variable repetida, campo `T` ausente, `dH` sin campo | `Test/test_coupling.py` | pasa |
| `D(c)` exacta (Kirchhoff) | P1 con 2 puntos de Gauss es exacto en los nodos para `D = D0 (1 + b c)` | `Test/test_multifield_diffusion.py` | pasa (1e-9) |
| `k(c)` y `D(T)` acoplados | perfil exacto con un campo conductor lineal; orden temporal-espacial | `Test/test_multifield_diffusion.py` | orden 2 |
| Leyes multicampo | jacobiano (1D y 2D) frente a diferencias finitas, conservación transitoria con `D(c)`, errores de campo ausente | `Test/test_multifield_diffusion.py` | pasa |
| SUPG 1D | solución nodalmente exacta de convección-difusión con Pe = 20, 50, 500; Galerkin oscila | `Test/test_convection_supg.py` | error < 1e-8 |
| SUPG 2D y fuente | 2D con flujo en x = 1D; manufacturada con fuente consistente | `Test/test_convection_supg.py` | orden 2 |
| Velocidad compartida | calor y especie con una sola `setVelocity` siguen el mismo perfil exacto; transitorio llega al estacionario estabilizado | `Test/test_convection_supg.py` | pasa |
| T3: elemento de referencia y geometría | partición de la unidad, regla de Gauss, áreas, perímetro y normales (identidades de superficie cerrada) | `Test/test_triangles_gmsh.py` | pasa (1e-12) |
| T3: parche | `T = 2x + 3y` exacto con Dirichlet y flujo | `Test/test_triangles_gmsh.py` | pasa (1e-10) |
| T3: manufacturada y reacción-difusión | Poisson `sin sin`; `cosh` analítica con reacción de primer orden | `Test/test_triangles_gmsh.py` | orden 2 |
| gmsh: anillo y grupos | solución logarítmica en un cuarto de anillo; grupos físicos cubren el contorno; Q4 de gmsh exacto | `Test/test_triangles_gmsh.py` | pasa |
| AMG y solvers iterativos | CG con AMG, iLU y Jacobi igualan a PARDISO (1e-8); iteraciones de AMG casi constantes (8-10 de 2.6 mil a 160 mil incógnitas) frente a CG sin precondicionar (72 a 293) | `Test/test_solver_scaling_output.py` | pasa |
| Newton iterativo | GMRES + AMG en cada paso de Newton igual a Newton directo con `k(T)` | `Test/test_solver_scaling_output.py` | pasa (1e-7) |
| Factorización reutilizada | transitorio lineal con una sola factorización (PARDISO y SuperLU); `solve()` repetido solo refactoriza si cambia la matriz | `Test/test_solver_scaling_output.py` | pasa |
| Análisis de PARDISO reutilizado | Newton con `k(T)`: un solo análisis para todas las tangentes y la misma solución que con una factorización completa por iteración; un patrón nuevo se analiza de nuevo | `Test/test_solver_scaling_output.py` | pasa (1e-12) |
| Residuo y tangente compilados del flujo y refinamiento a demanda | residuo y tangente (1e-11, con τ en el estado y en otro) de `FlowTerm` con `jax.numpy` frente al de numpy en Q4, T3, Q9, T6, hex8, tet4, hex27 y tet10 (ley de viscosidad, inercia, SUPG/PSPG, calentamiento, flotación, axisimétrico, paso de tiempo y nivel anterior); transitorio BDF2 con uno y otro; PARDISO sin sus dos pasos fijos de refinamiento frente a con ellos | `Test/test_flow_kernel.py` | pasa (7); residuo 1e-12; transitorio u 1e-9; solución 1e-12 en una matriz mal escalada |
| Salida VTK | `.vtu` (Q4, T3, línea) y serie `.pvd` releídos y comparados con malla y solución | `Test/test_solver_scaling_output.py` | pasa |
| Newton ante una reacción desbocada | nunca deja NaN: se detiene con aviso y conserva el último estado finito | `Test/test_coupling.py` | pasa |
| Operadores vectoriales | bloques = escalar ⊗ I, simetría, núcleo de movimientos rígidos, energía de corte puro, divergencia y su traspuesta | `Test/test_fluids_foundation.py` | pasa (1e-12) |
| Viscoso `-∇·(2μ ε(u)) = f` | manufacturada, Q4 y T3, mallas 4 a 32 | `Test/test_fluids_foundation.py` | orden 2.00 (Q4), 1.99 (T3) |
| Tracciones y Dirichlet por componente | deformación pura exacta con paredes de simetría y tracciones, malla distorsionada | `Test/test_fluids_foundation.py` | pasa (1e-10) |
| Campo vectorial transitorio y VTK | decaimiento `exp(-2π²t)` de dos componentes; `.pvd` con vectores de 3 componentes | `Test/test_fluids_foundation.py` | pasa |
| Leyes con gradientes | reproducen difusión, convección y operador viscoso; jacobiano vector + escalar no lineal frente a diferencias finitas (Q4, T3) | `Test/test_fluids_foundation.py` | pasa (1e-7 relativo) |
| Ley de potencia en canal (`p`-Laplaciano) | perfil analítico, Newton desde el perfil newtoniano | `Test/test_fluids_foundation.py` | n = 0.5: orden 2.00; n = 1.5: orden 1.6 (regularidad `C^{1,2/3}` del perfil exacto) |
| Darcy | 1D con fuente (exacto en nodos); 2D lineal con permeabilidad tensorial y gravedad; inyección; hidrostática sin flujo | `Test/test_fluids_foundation.py` | pasa (1e-11) |
| Darcy → convección | `ht` y `mt` con la velocidad de Darcy en Gauss = con la velocidad constante equivalente | `Test/test_fluids_foundation.py` | pasa (1e-12) |
| Stokes: parche | `u = (y, x)`, `p = 2x + 3y` con fuerza de cuerpo, mallas distorsionadas Q4 y T3 | `Test/test_stokes.py` | exacto (1e-10) |
| Stokes: Poiseuille | entrada parabólica, salida desarrollada; caudal entrante = saliente | `Test/test_stokes.py` | Q4 nodalmente exacto (1e-11); T3 orden 2 en u y en la caída de presión; caudal 1e-12 |
| Stokes: PSPG sin esfuerzo recuperado | misma prueba | `Test/test_stokes.py` | caída de presión orden 1.5 (error 1.1 % con 16 elementos en la altura) |
| Stokes: solución exacta | `ψ = x eˣ sin y`, tracción exacta en un lado | `Test/test_stokes.py` | u orden 2; p orden 1 (máximo) y 1.5 (cuadrático), Q4 y T3 |
| Stokes: cavidad | `ψ_min = -0.1001` en `y ≈ 0.764` (Shankar y Deshpande 2000), simetría especular, caudal neto nulo en `x = 0.5` | `Test/test_stokes.py` | -0.10011 en y = 0.766 (64×64); simetría 1e-12 |
| Stokes: plano de simetría | media canal con simetría = canal completo en los nodos comunes | `Test/test_stokes.py` | 1e-12 |
| Stokes: arranque entre placas | serie de Fourier con Crank-Nicolson; límite estacionario con Euler | `Test/test_stokes.py` | u 1.2e-3 relativo; estacionario exacto, p → 0 |
| Navier–Stokes: tangente | convección + SUPG + PSPG + LSIC + esfuerzo recuperado frente a diferencias finitas (τ congelado), Q4 y T3 | `Test/test_navier_stokes.py` | 1e-10 relativo |
| Navier–Stokes: Kovasznay (Re = 40) | solución exacta, tracción exacta en la salida, mallas 8 a 32 | `Test/test_navier_stokes.py` | u orden 1.8–2.1, p orden 1.9–2.0; Newton 5–7 iteraciones |
| Navier–Stokes: cavidad Re = 100 | u en x = 0.5 frente a Ghia et al. (1982) | `Test/test_navier_stokes.py`, `Example_NavierStokes_Cavity.py` | 0.006 (32×32 y 64×64); u_min = -0.2143 |
| Navier–Stokes: cavidad Re = 400 y 1000 (ejemplo) | u_min en x = 0.5 frente a Ghia (-0.3273 en y = 0.281; -0.3829 en y = 0.172) | `Example_NavierStokes_Cavity.py` | -0.3305 en y = 0.281; -0.3925 en y = 0.172 (64×64); vórtice principal en (0.53, 0.56) |
| Navier–Stokes: canal desarrollado | Poiseuille con inercia (Re = 100) nodalmente exacto en Q4 | `Test/test_navier_stokes.py` | 1e-10 |
| Navier–Stokes: límites | ρ → 0 igual a Stokes; Picard converge a la misma solución (17 frente a 6 iteraciones) | `Test/test_navier_stokes.py` | pasa |
| Leyes de viscosidad | límites newtoniano y de potencia de Carreau y Cross, Cross–WLF en `T = D2`, esfuerzo de Bingham y Herschel–Bulkley más allá de la fluencia, Arrhenius | `Test/test_non_newtonian.py` | pasa |
| Ley de potencia en canal (n = 0.5) | perfil analítico, presión lineal | `Test/test_non_newtonian.py` | orden 2.00 (error 1e-3 con 32 elementos) |
| Bingham (Papanastasiou, m = 2000) en canal | perfil con tapón analítico | `Test/test_non_newtonian.py` | error 2e-4; tasa de corte en el tapón < 0.1 % de la de pared |
| Calentamiento viscoso (Brinkman) | Couette con paredes isotermas: T parabólica exacta | `Test/test_non_newtonian.py` | exacto en los nodos (1e-9), Q4 y T3 |
| μ(T) en Couette | exponencial: nodalmente exacto (la media de Gauss es proporcional a la exacta); Arrhenius frente a cuadratura | `Test/test_non_newtonian.py` | 1e-12; orden 2.00 |
| Convección por la velocidad calculada | flujo tapón de `ff` = velocidad constante en `ht`, con y sin SUPG | `Test/test_non_newtonian.py` | 1e-9 |
| Jacobiano acoplado u–p–T | Carreau + Arrhenius, inercia, PSPG con esfuerzo recuperado, calentamiento, convección del calor con SUPG, frente a diferencias finitas (τ congelado) | `Test/test_non_newtonian.py` | 1e-7 relativo |
| Dado de rendija (ejemplo) | caudal conservado; aumento de la temperatura de mezcla (0.29 K) menor que el adiabático Δp/ρCp (0.48 K) | `Example_Polymer_Slit_Die.py` | coherente |
| Axisimétrico: medidas y operadores | volumen `∫r dr dz`, superficies lateral y de tapa, `div(r, -2z) = 0` con el término de aro, energía viscosa | `Test/test_axisymmetric.py` | exacto (1e-12) |
| Axisimétrico: conducción radial | cilindro hueco (perfil logarítmico); cilindro macizo con fuente (eje natural) | `Test/test_axisymmetric.py` | orden 1.98; error < 2 % con 8 elementos |
| Hagen–Poiseuille | caudal conservado; perfil y gradiente de presión con el caudal discreto | `Test/test_axisymmetric.py` | u orden 1.8; p orden 1.95 (Q4) y 1.5 (T3) fuera del eje, orden 1 en el eje (0.4 %) |
| Extensión uniaxial | `u = (-a r/2, a z)`, presión constante, malla distorsionada | `Test/test_axisymmetric.py` | exacto (1e-10), también la presión |
| Ley de potencia en tubo (n = 0.5) | perfil analítico y caudal | `Test/test_axisymmetric.py` | orden 2.03 |
| Jacobiano axisimétrico acoplado | Carreau + Arrhenius, inercia, PSPG con términos de aro, calentamiento, convección del calor | `Test/test_axisymmetric.py` | 1e-7 relativo |
| Reómetro capilar (ejemplo) | viscosidad "medida" (Rabinowitsch) frente a la ley Cross del modelo | `Example_Capillary_Rheometer.py` | 0.3–1.1 % (2.2 % en el extremo, n' unilateral) |
| Taylor–Green (Re = 10 en [0, π]², paredes deslizantes) | solución exacta; error temporal frente a una referencia de paso fino en la misma malla | `Test/test_transient_flow.py` | u 3e-4, p 1e-3 (24×24); Euler orden 1.0, BDF2 orden 2.0; Crank–Nicolson orden 2 en u y, referida a t_{n+1}, también en p (`Test/test_time_and_scale.py`) |
| Arranque entre placas con inercia | serie de Fourier; presión monótona (sin oscilación), igual en CN y BDF2 | `Test/test_transient_flow.py` | u 1e-3 relativo |
| Límite estacionario | cavidad Re = 10 con Carreau: final del transitorio BDF2 = solución estacionaria de Newton | `Test/test_transient_flow.py` | 1e-10 |
| Tangente transitoria | flujo + calor con el contexto de paso frente a diferencias finitas | `Test/test_transient_flow.py` | 1e-7 relativo |
| Calor transitorio convectado | flujo tapón de `ff` = velocidad prescrita en `ht`, con SUPG | `Test/test_transient_flow.py` | 1e-8 |
| Fuerzas por reacciones | canal: paredes = Δp H; Couette: −μU L/H; tubo: Δp πR² | `Test/test_transient_flow.py` | 1e-10 |
| Cilindro de Schäfer–Turek 2D-2 (Re = 100, ejemplo) | C_D,max 3.22–3.24; C_L,max 0.99–1.01; St 0.295–0.305 | `Example_Cylinder_Vortex_Shedding.py` | 2926 nodos, BDF2 dt = 0.01: C_D,max 3.231 (dentro); C_L,max 0.966 (−2.4 %); St 0.2905 (−1.5 %); 6.7 min (15 min con Newton completo) |
| Convección natural (de Vahl Davis 1983) | Nusselt de la pared caliente por reacciones, u_max y v_max en los planos medios; Ra = 1e3–1e5 (32×32) y 1e3–1e6 (48×48, ejemplo) | `Test/test_buoyancy.py`, `Example_Natural_Convection.py` | 32×32: Nu < 0.4 %, velocidades < 1.7 %; 48×48: Nu < 0.2 %, u_max < 0.9 %, v_max < 1.9 %; calor entrante = saliente (1e-10) |
| Estratificación estable | calentada por arriba: reposo y presión cuadrática | `Test/test_buoyancy.py` | Q4 exacto (1e-10); T3 corrientes espurias de orden 3 (no robusto en presión) |
| Especies en el flujo calculado | Le = 1: especie = temperatura; flotación solutal = térmica | `Test/test_buoyancy.py` | 1e-8 |
| Tangente con flotación | térmica y solutal, Carreau, inercia, calor y especie con SUPG, estacionario y paso de Crank–Nicolson | `Test/test_buoyancy.py` | 1e-7 relativo |
| Flujo de calor por reacciones | pared plana: k ΔT / L | `Test/test_buoyancy.py` | 1e-12 |
| Distancia a la pared | placas paralelas; pared que termina; cilindro (convexo) | `Test/test_time_and_scale.py`, `Test/test_turbulence.py` | exacta en paredes rectas (1e-13); cilindro: error de las cuerdas, 9.6e-4 (T3) y 2.4e-4 (T6) con h = 0.04 |
| Canal turbulento (Spalart–Allmaras) | Re_τ = 180, 395 (prueba) y 590 (ejemplo): u⁺ = y⁺, ley de pared de Reichardt, U_c⁺ de la DNS de Moser, Kim y Mansour (1999), C_f de Dean | `Test/test_turbulence.py`, `Example_Turbulent_Channel.py` | subcapa < 2 %; ley de pared < 7 %; U_c⁺ +1.0 %, −0.4 %, −2.3 %; C_f −4 a −6 %; independiente de la malla; Newton 12–17 |
| Límite laminar | sin turbulencia de entrada SA no produce ν̃: Poiseuille | `Test/test_turbulence.py` | ν̃ = 0 (1e-12) |
| Tangente con SA | u, p, ν̃ de ambos signos y la viscosidad turbulenta, frente a diferencias finitas | `Test/test_turbulence.py` | 1e-6 relativo |
| Solver no lineal: misma solución por cualquier camino | cavidad Re = 100: Newton, pseudo-transitorio y subrelajación por campo | `Test/test_nonlinear_globalization.py` | u 1e-7, p 1e-6; 5, 7 y 20 iteraciones |
| Pseudo-transitorio en casos frágiles (sin continuación) | cavidad Re = 5000 desde el reposo (Ghia); Bingham `m` = 2000 sin arranque newtoniano; Cross–WLF desde la temperatura fría | `Test/test_nonlinear_globalization.py` | 24 iter., error 0.037; 128 iter. (Newton 172), error 2e-4; 8 iter., T 1e-6 |
| Escalado por campo | SA en canal Re_τ = 395 desde un estado uniforme: antes Newton se estancaba (200 iter., U_c⁺ = 8) | `Test/test_nonlinear_globalization.py` | 12 iter., U_c⁺ = 20.05 (DNS 20.1) |
| Canal k-ω SST frente a un resolvedor 1D independiente | Re_τ = 180 y 395 (prueba) y 590 (a mano): diferencias finitas con ω como incógnita, sin código del proyecto | `Test/test_sst.py` | U_c⁺, U_b⁺ y k máx. a < 1 %; 9–10 iteraciones |
| Canal k-ω SST frente a la DNS | U_c⁺ de Moser, Kim y Mansour (1999), subcapa y ley de pared de Reichardt | `Test/test_sst.py` | U_c⁺ −3.6 %, −2.5 % y −4.3 % a Re_τ = 180, 395 y 590, igual en el resolvedor 1D (el déficit es del modelo); subcapa < 2 %; ley de pared < 7 % |
| k-ω SST: independencia del arranque y la malla; tangente; transitorio | estado uniforme, malla doble, diferencias finitas en Q4 y T3, BDF2 desde el estacionario | `Test/test_sst.py` | u 1e-5 (126 iter.); U_c⁺ < 0.5 %; tangente 1e-6; u 1e-5 |
| Residuo sin tangente | `System.residual` = R de `residual_and_tangent`: flujo con ley de viscosidad, calentamiento, flotación, axisimétrico, SA, SST y las leyes genéricas; estacionario, paso de tiempo y nivel antiguo | `Test/test_modified_newton.py` | 1e-12 relativo |
| Newton modificado en transitorio | cavidad con BDF2, Crank–Nicolson y Euler implícito frente a Newton completo; arranque muy no lineal | `Test/test_modified_newton.py` | u, p < 1e-8; 123–141 tangentes pasan a 3–5 |
| Parada ante un residuo no finito en transitorio | se detiene con aviso y conserva los pasos válidos | `Test/test_modified_newton.py` | pasa |
| Taylor–Hood: elementos y mallas | T6 y Q9: funciones de forma, derivadas, regla de 7 puntos (grado 5), geometría, normales, proyección L2 consistente, VTK | `Test/test_taylor_hood.py` | pasa |
| Taylor–Hood: soluciones exactas | Poiseuille y Hagen–Poiseuille, **también en el eje** | `Test/test_taylor_hood.py` | u, p a redondeo (1e-11), Q2/Q1 y P2/P1 |
| Taylor–Hood: Kovasznay (Re = 40) | solución exacta, mallas 12 a 48 | `Test/test_taylor_hood.py` | u orden 2.7–3.1; p orden 2.0 (Q2/Q1) y 3.0 (P2/P1, pre-asintótico; 2.1 sin LSIC); restricción de la presión 1e-10 |
| Taylor–Hood: cavidad frente a Ghia | desde el reposo: Re = 100 (16×16), Re = 1000 (32×32) | `Test/test_taylor_hood.py` | error < 0.01; a Re = 5000 (64×64, a mano) 0.023–0.027 |
| Taylor–Hood: Schäfer–Turek 2D-1 (Re = 20, elementos curvos) | C_D 5.57–5.59; C_L 0.0104–0.0110; Δp 0.1172–0.1176 | `Test/test_taylor_hood.py` | P2/P1, 40 554 incógnitas: 5.5794, 0.0107, 0.1174 (dentro). T3, 40 236: 5.5804, 0.0109, 0.1180 (Δp fuera, y sigue en 0.1180 con 157 629) |
| Taylor–Hood: tangente, ley de potencia, transitorio | inercia, Carreau, calentamiento, flotación y calor frente a diferencias finitas; canal n = 0.5; BDF2 hasta el estacionario | `Test/test_taylor_hood.py` | 1e-10; u 9e-6 y 2e-5 con 32 elementos (igual orden 1e-3); 1e-6 |
| Taylor–Hood: corrientes espurias con flotación | estratificación en malla graduada | `Test/test_taylor_hood.py` | orden 3; **no llegan a redondeo** (5e-4 en P2/P1 frente a 1.4e-3 en T3; Q4 da 9e-5, mejor que Q2/Q1, 4e-4) |
| Dados: contracción plana 4:1 | corrección de Couette y caída con Cross; igual orden frente a Taylor–Hood | `Test/test_taylor_hood.py` (newtoniano); Cross a mano | C ≈ 0.374: Q2 con 7 455 incógnitas, 0.3737; T3 con 397 545, 0.3754. Cross: Q2 con 26 649 (7.6 s), 11.738 bar; T3 con 397 545 (281 s), 11.739 bar (convergido 11.737) |
| Dados: reómetro capilar (Cross, axisimétrico) | viscosidad recuperada y pérdida de entrada, 5 caudales | a mano | Q2 con 6 198 (4.7 s) iguala a T3 con 74 793 (88 s): caída 61.38 frente a 61.37 bar; pérdida de entrada 2.51 y 2.50 bar |
| Dados: rendija (Cross–WLF, calentamiento) | gradiente desarrollado frente al exacto; temperatura; caída total | a mano | gradiente: Q2 con 15 939, 0.0001 %; Q4 con 62 595, 0.0044 %. T de mezcla igual (230.284 °C). **Caída total: Q4 mejor**: Q4 estable en 9.7426 bar; Q2 aún sube lentamente (9.7355 con 248 067), por la entrada |
| Condiciones de contorno en el tiempo | pared oscilante (solución exacta), pulso de presión (Womersley), rampa de temperatura | `Test/test_time_and_scale.py` | orden 2 con BDF2 y Crank–Nicolson; rampa exacta (1e-11) |
| Paso adaptativo (BDF2) | arranque de una pared frente a la serie de Fourier; pulso | `Test/test_time_and_scale.py` | pasos ∝ tol^(−1/3) (39, 67, 126, 251); con 67 pasos, el error en t = 0.05 de 400 pasos fijos |
| Tubería turbulenta (axisimétrico) | factor de fricción frente a la ley de Prandtl, Re_τ = 360 y 1000 | `Test/test_time_and_scale.py` | SA +1.9 % y +2.1 %; SST +6.1 % y +3.3 %; tangente de SST 1e-6 |
| Precondicionador de bloques (GMRES) | Stokes en cavidad, Q2/Q1 y P2/P1; Carreau con viscosidad que varía 100 veces | `Test/test_time_and_scale.py` | 68, 73, 83, 92, 100 iteraciones de 3 267 a 789 507 incógnitas; misma solución que PARDISO (u 2e-9, p 8e-6) |
| Cross–WLF con presión (`D3`) | valores de la ley; tangente en Q4, T3, Q9 y T6; rendija larga frente a la lubricación | `Test/test_regions_pressure.py` | tangente 1e-6; p a 1.6e-4 de la lubricación, con `b Δp` = 0.53 |
| Materiales por región | índices de elemento; pared compuesta; Couette de dos capas | `Test/test_regions_pressure.py` | exactos (1e-11) |
| Viscoelástico: ecuación y tangente | `b' b + b b'` = ecuación de `c` (1e-12); tangente con y sin DEVSS-G, en un paso de tiempo y axisimétrica | `Test/test_viscoelastic.py` | tangente 1e-10 |
| Viscoelástico: flujos cortantes | Couette exacto; canal y tubería; Giesekus frente a su forma cerrada | `Test/test_viscoelastic.py` | Couette 1e-8; canal orden 2.0 en u y p, 1.7–1.9 en τ; viscometría 1e-6 |
| Viscoelástico: transitorio | corte y extensión homogéneos frente a `solve_ivp`; arranque de Couette frente a un método de líneas independiente | `Test/test_viscoelastic.py` | orden 2; velocidad 3.4e-5 |
| Viscoelástico: espectro | G′ y G″ de tres modos en oscilación pequeña; un modo partido en dos iguales | `Test/test_viscoelastic.py` | 0.8243/0.8242 y 2.1261/2.1270; 1e-8 |
| Cilindro en canal (Oldroyd-B, β = 0.59) | arrastre frente a Hulsen et al., tabla de arXiv:2308.09394 | `Test/test_viscoelastic.py` (malla gruesa); fina a mano | 88 530 incógnitas: 0.000–0.05 % hasta Wi = 0.9; 24 140: 0.64 % a Wi = 1 |
| Contracción plana 4:1 (Oldroyd-B, β = 1/9) frente a Alves et al. 2003 | X_R / h y u máx. en el eje (tablas citadas en arXiv:2112.06829), tres mallas con elemento de esquina 0.0375, 0.0187 y 0.0094 h | `Test/manual/contraction_alves.py`; `Test/test_viscoelastic.py` (gruesa) | h/16, Wi ≤ 2: X_R a ≤ 0.33 %, u máx. a ≤ 0.22 %; h/8 a Wi = 3: +4.8 % y +0.94 %, a Wi = 4: X_R +6.8 %. Ver la sección de límites |
| Viscoelástico: solución manufacturada | u, p y b suaves con fuentes por derivación automática (`ve.setSource`), Oldroyd-B y Giesekus, Wi ~ 1 | `Test/test_viscoelastic.py` | orden 2.0–2.6 en u, 2.0–2.3 en p, 2.0 en b (Q9 y T6) |
| Reómetro multimodo | fluido inelástico de igual viscosidad; difusión localizada frente a sin ella | `Test/test_viscoelastic.py` (modo largo, malla gruesa); `Example_Viscoelastic_Rheometer.py` | τ_w igual a 4 cifras; caída a ≤ 1 % donde ambos convergen |
| Deslizamiento en pared | Poiseuille con Navier (exacto en Taylor–Hood); límites adherido y libre; ley de potencia; umbral; tangente; canal Oldroyd-B | `Test/test_slip_ptt.py` | 1e-10; 1e-7; umbral a 0.1 %; tangente 1e-7 |
| Análisis de Mooney | capilares de dos radios, ley de potencia con Navier, axisimétrico | `Test/test_slip_ptt.py` | recupera u_s = 0.07500 dado, a < 0.2 %, y la tasa verdadera a < 0.5 % |
| Llenado Hele-Shaw (plano medio), isotermo | fluidez del espesor (newtoniano y ley de potencia exactos); tira a caudal constante y disco con entrada central frente a sus soluciones exactas, newtoniano y ley de potencia n = 0.35 | `Test/test_hele_shaw.py`, `Test/manual/hele_shaw_strip.py`, `Test/manual/hele_shaw_disk.py` | fluidez 3e-12; masa frente a Q t 1e-14; tira: presión de entrada +1.54, +0.78, +0.39 % (orden 1 en el volumen de control); disco: frente a un volumen de control del radio exacto, presión de entrada −0.13 % (1 mm) y −0.01 % (0.5 mm), ley de potencia +0.14 % |
| Llenado Hele-Shaw no isotermo (temperatura en el espesor) | fluidez celda a celda con T y capa congelada; placa quieta que se enfría frente a su serie (pared a T de molde y Bi = 2); problema de Graetz frente a una marcha independiente (scipy); balance de energía con paredes adiabáticas; límite isotermo; tiro corto | `Test/test_hele_shaw_thermal.py` | fluidez frente a GapFluidity 4e-7, capa congelada exacta; placa: error máximo 0.21 y 0.12 K (orden 1 en el tiempo); Graetz: error de la T media 2.8 y 1.5 K a 2 L_G de 177 K de caída (orden 1 en el volumen de control); calor del fundido frente al trabajo de la entrada 2e-13; límite isotermo 3.7e-5; tiro corto con la masa a 3e-16 |
| Empaque Hele-Shaw con Tait | difusión de la presión en una tira cerrada (ρ = ρ0 e^{κp}: ρ obedece una difusión lineal exacta) frente a su serie; cavidad sellada que se enfría a masa constante (estado de Tait, piso a presión ambiente, contracción exacta); masa de llenado y empaque no isotermos | `Test/test_hele_shaw_packing.py` | densidad frente a la serie 3.7e-3 y 1.9e-3 del aumento (orden 1 en paso y malla juntos); masa frente al caudal de la entrada 1e-12; contracción 9.6872 % exacta a 1e-9; masa del empaque 1e-13 |
| Llenado Hele-Shaw compresible y calentamiento por compresión | límite casi incompresible frente a la etapa 1 con cambio V/P al 95 %; compresión adiabática uniforme de 0 a 100 MPa frente a una integración independiente por lotes de partículas | `Test/test_hele_shaw_packing.py` | tiempo de llenado exacto, presión de entrada 9e-10, masa frente al caudal de la entrada 4e-16; subida de temperatura 16.307 K frente a 16.303 K (3e-4) |
| Cristalización en el llenado Hele-Shaw | tasa de Nakamura / Hoffman–Lauritzen frente a la fórmula; Avrami isotermo; cristalización adiabática con calor latente frente a la conservación de la energía y a `solve_ivp`; fluidez con piel cristalizada; pvT con X; llenado y empaque cristalizando | `Test/test_hele_shaw_crystallization.py` | tasa 3e-15; Avrami 1e-16; energía 2e-15 de L, X frente a `solve_ivp` 2.4e-5 y 5.9e-6 (orden 2); fluidez exacta; pvT exacto en sus ramas; masa del empaque 8e-15 |
| Cabezal plano con percha (`FlatDie`) | curvas reducidas frente a las fluideces exactas de ley de potencia; diseño de Winter–Fritz frente a su teoría; cabezal en T newtoniano frente a lubricación; desplazamiento de temperatura; MFR del PP de la biblioteca | `Test/test_flat_die.py` | curvas < 1e-4; reparto ±0.5 % y presión < 1 %; cabezal en T 0.2 % lejos del centro (2.5 % en la esquina); MFR 7–9. Sin experimentos ni 3D |
| Límites de la marcha pseudo-transitoria (`cflMax`, `nonlinearTol`) | cavidad Re = 100 con y sin límite de CFL y con tolerancia laxa | `Test/test_nonlinear_globalization.py` | misma u a 1e-7; 7 iteraciones libre, 167 con CFL ≤ 5, 63 con tolerancia 1e-4 |
| 3D, fase 0: elementos y mallas | tet4, tet10, hex8, hex27: cuadratura exacta hasta su grado (tetraedro 1, 4, 14 y n³ puntos: grados 1, 2, 5 y 2n − 1), delta de Kronecker, derivadas y hessianos frente a diferencias finitas, caras en el orden de su elemento de faceta; cajas (`generate3DMesh`); prueba de parche en mallas distorsionadas; Poisson manufacturado en un cubo; superficie, normales y teorema de la divergencia en un cubo distorsionado y una esfera; gmsh 3D con grupos; VTK 3D ASCII y binario | `Test/test_3d_foundation.py` | pasa (13); orden L2 2.00 (hex8), 1.95 (tet4), 2.97 (hex27), 3.02 (tet10); esfera de gmsh con tamaño 0.3: área a 1.6e-2 (tet4) y 7.3e-5 (tet10 curvo) |
| 3D, fase 1: calor, especies y Darcy | parche T = 2x + 1 con flujo y convección en caras; Poisson manufacturado por `ht`; enfriamiento de un cubo frente a la serie de Fourier (BDF2); capa límite con SUPG frente a la exacta 1D; convección–difusión manufacturada con SUPG; difusión–reacción = 1D; flujo de especies en una cara; Darcy con permeabilidad 3 × 3 y gravedad, hidrostática, inyección que transporta calor; solver automático en 3D | `Test/test_3d_scalars.py` | pasa (9); parche 1e-10 en los 4 elementos; L2 orden 2.00/1.95/2.97/3.02; centro del cubo a 1.7e-3 de la serie con hex27 6³ y dt = 0.0025 (5.0e-4 con dt/2); SUPG en hex8 nodalmente exacto (3e-16), en tet4 0.33 (Galerkin 1.23; T3 en 2D, 0.19); SUPG manufacturado orden 2.8 (hex8), 2.1 (tet4), 3.4 (hex27), 3.6 (tet10); Darcy exacto a 1e-10 |
| 3D, fase 2: Stokes y Navier–Stokes | Poiseuille plano (paredes y simetría en caras); conducto rectangular frente a su serie de Fourier (comprobada aparte: ecuación, paredes, caudal); tubería de gmsh (tet10 curvos) frente al modelo axisimétrico del código; Navier–Stokes estacionario con la solución exacta de Ethier y Steinman (1994) y fuerza ν d² u (comprobada por diferencias finitas); GMRES + bloques frente a PARDISO | `Test/test_3d_flow.py` | pasa (7 de las 9); Poiseuille exacto (1e-14) en hex27, tet10 y hex8 con PSPG, tet4 7e-3; conducto: orden L2 3.0 (hex27), 3.3 (tet10), 2.0 (hex8), caudal a 1.6e-4 (hex27 8²); tubería: caudal a 4e-5 y u nodal a 9e-4 de u_máx con 2554 tet10; Ethier–Steinman (ν = 0.1): u orden 3.3/3.3/1.95 y p orden 2.1/2.2/2.0 (hex27/tet10/hex8); bloques: 75–95 iteraciones, casi independientes de la malla |
| 3D, fase 2 (pendientes cerrados): transitorio, SUPG/PSPG, bloques con inercia | Ethier–Steinman transitorio con BDF2 y condiciones con f(t); SUPG/PSPG de Taylor–Hood en Ethier–Steinman a ν = 0.1 y 0.002; presión de esquina en T6 (2D, `Test/test_quadratic_gaps.py`) | `Test/test_3d_flow.py` (9) | a t = 1, error relativo de u 3.0e-3 (hex27 4³, dt = 0.05, el espacial); orden temporal 2.5; ν = 0.002 en hex27 4³: u 6.6e-2 con SUPG/PSPG frente a 1.4e-1; tet10 4³ sin SUPG no converge |
| 3D, fase 3: fluidos de polímeros | el mismo canal plano resuelto en 2D y como losa 3D (simetría en z) con ley de potencia, Carreau–Yasuda, Cross–WLF con D3 y calentamiento viscoso acoplado al calor, densidad exponencial, Tait térmico con calentamiento por compresión (transitorio) y deslizamiento de Navier y de potencia; tangente 3D completa frente a diferencias finitas; ley de deslizamiento isótropa; dado rectangular ancho frente a placas paralelas | `Test/test_3d_polymer.py` | pasa (7); 3D − 2D entre 3e-15 y 8e-11 en todas las físicas; ley de potencia frente al perfil exacto 6e-4; deslizamiento exacto (4e-12, 2e-10); tangente 3e-8 (hex27) y 3e-9 (tet10); dado newtoniano: q/q_placas 0.84179, 0.92089, 0.96045 con W/H = 4, 8, 16 frente a la serie 0.84244, 0.92122, 0.96061; ley de potencia n = 0.4: déficit 0.30, 0.155, 0.080 (∝ H/W) |
| 3D, fase 4: viscoelástico | ecuación de la raíz b con 6 componentes frente a la de c (b'b + bb' = Lc + cLᵀ + f) y frente a la plana embebida; flujos homogéneos 3D (corte, extensión uniaxial, gradiente general) con BDF2 frente a `solve_ivp`; tangente 3D con DEVSS-G de 9 componentes, desplazamiento WLF, calentamiento y tracción de salida; Couette y canal de Giesekus en losa 3D frente a 2D; conducto rectangular: Oldroyd-B rectilíneo y newtoniano, Giesekus con flujo secundario | `Test/test_3d_viscoelastic.py` | pasa (5); ecuación 1e-15 en Giesekus, Oldroyd-B y los dos PTT; homogéneos de orden 2.0 (error 2e-5 a 1e-4 con 80 pasos); tangente 2e-8; 3D − 2D 1e-14 (Couette) y 3e-9 (canal); conducto: secundario de Oldroyd-B 1.5e-3 → 1.5e-4 de u_máx al refinar la sección, de Giesekus 1.6e-3 → 2.1e-3 (14 veces mayor) |
| 3D, fase 4 (pendientes): no isotermo, difusión, modos, PTT, bloques, contracción | canal en losa 3D frente a 2D con Giesekus no isotermo (WLF, calentamiento del polímero y del solvente, calor convectado), difusión artificial localizada, dos modos PTT lineal y exponencial; GMRES + bloques con b y G frente a PARDISO en el conducto; contracción plana 4:1 en losa 3D frente a 2D y contracción cuadrada 4:1 (estudio manual) | `Test/test_3d_viscoelastic.py` (7), `Test/manual/contraction_3d.py`, `Test/manual/viscoelastic_3d_cost.py` | 3D − 2D de 4e-15 a 3e-9 en los cuatro casos (T a 9e-10); bloques: misma solución (3e-15) y mismos pasos de Newton, 105–120 iteraciones de Krylov (200–290 en la sección fina); contracción plana: C de la losa a 1.7e-4 (De = 0.1) y 2.2e-3 (De = 0.5) del 2D, no exacto porque en una malla no estructurada el h de SUPG no se puede igualar |
| 3D, fase 5: turbulencia | distancia a la pared a caras (cubo exacto, esfera de gmsh); canal SA y SST a Re_τ = 180 en losa 3D frente al 2D y a la DNS (Moser, Kim & Mansour 1999, el valor ya guardado en las suites 2D); tangente 3D acoplada SA y SST en hex8 y hex27; conducto cuadrado SA en hex27 | `Test/test_3d_turbulence.py` | pasa (4); cubo 1e-12; esfera 3.3e-2 (tet4) y 8.3e-3 (tet10); U_c⁺ 18.491 (SA) y 17.645 (SST) en 3D y en 2D (DNS 18.3), perfil 3D − 2D 3e-6 (orden igual: el h de PSPG no se iguala en malla graduada); tangente 3e-8; conducto: flujo secundario 2e-16 (Boussinesq lineal: no hay flujo secundario de segunda especie), reacciones de pared = fuerza de volumen a 1e-8 |
| 3D, fase 6: llenado Hele-Shaw sobre la superficie media de una pieza 3D | discretización de superficies (área, gradiente tangencial unitario de la longitud de arco en una tira con dos pliegues, normales del contorno en el plano de cada elemento); junta en T como arista interior; caja abierta de gmsh con `surface=True`; tira plegada 90° frente a la plana (isometría): isoterma newtoniana y ley de potencia en Q4 y T3, no isoterma, llenado compresible con Tait + empaque + enfriamiento; unión en T de placas de 3, 2 y 1 mm frente a la solución exacta del reparto | `Test/test_hele_shaw_surface.py` | pasa (5); plegada − plana 2e-14 (isoterma y no isoterma, T a 1.5e-11 K), 1.6e-7 con empaque (la tolerancia de su Newton); unión en T: relación de volúmenes 4.137 y 4.067 (exacta 4) y presión de entrada +5.4 y +2.2 % con celdas de 2 y 1 mm (orden 1), masa 4e-14 |
| Inyección, fase 0: llenado Hele-Shaw por lotes y más rápido (`fill(batch=...)`) | ensamblaje de patrón fijo frente al de COO; disco con entrada central por lotes del 20 % del frente (masa, presión exacta, tiempos de llenado del llenado nodo a nodo); energía exacta del traspaso del exceso con paredes adiabáticas; llenado térmico por lotes frente a nodo a nodo; el compresible rechaza los lotes; caja de `Example_Filling_Box_3D.py` y pieza del cuaderno frente al código anterior | `Test/test_hele_shaw_batch.py`, `Test/manual/hele_shaw_scaling.py` | pasa (5); ensamblaje 9e-16; disco: masa 2e-15, presión −0.53 % (−0.36 % nodo a nodo), tiempos de llenado a 0.37 % del tiempo de llenado (rms), 4.6 veces menos pasos; energía 3e-14; térmico: presión +0.05 %, T media a 1.8 °C, 2.2 veces menos pasos; con `batch=0` igual al código anterior a 2e-10 K y 1e-14 en presión; caja de 1850 nodos: 1296 s → 318 s (lote 0) y 83 s (lote 0.1, presión +0.07 %) |
| Inyección, fase 1: piezas desde CAD como doble superficie (`DualDomain`, `HeleShawFilling.from_dual_domain`) | placa escrita a STEP y releída (pieles y bordes, espesor, enlaces); cuña (lado plano exacto, inclinado h cos θ); placa con nervio (nervio a su ancho, base bajo el nervio por sus vecinos); tira sólida llenada con entrada en las dos pieles y en una (masa, misma presión y frente en ambas, presión frente a la exacta); tira no isoterma frente a la superficie media de los mismos triángulos; empaque rechazado; caja de `Example_Filling_Box_3D.py` como sólido STEP frente a su superficie media | `Test/test_dual_domain.py`, `Example_Filling_Box_STEP.py` | pasa (6); espesor 1e-16 en placa y nervio, cuña 2.0e-4 = θ²/2; tira: masa 1e-13, presión entre pieles 2e-7 (5.6e-4 con entrada en una), presión de entrada +1.44 % y −0.82 % (un volumen de control); no isoterma: presión +0.23 %, capa congelada a una celda de 10, T media a 1.9 K; caja STEP: presión 23.62 frente a 24.34 MPa (−3 %), capa congelada 31.9 frente a 32.5 %, nervio 0.257–0.875 frente a 0.258–0.888 s, último nodo 0.998 s en ambos |
| Inyección, fase 2: sistema de alimentación (`Source/Physics/Runners.py`, `HeleShawFilling.addRunners`) | fluidez del tubo (newtoniana y ley de potencia exactas, Cross creciente); canal que se llena antes que su cavidad, con la presión de entrada de la ley de potencia en la posición del frente; dos cavidades simétricas; molde de familia (tiras de 40 y 80 mm, ramas de 4 y 3 o 5 mm, entradas en abanico) frente a una integración independiente del balance de caudales (`solve_ivp`); calor que traen las entradas; compresible rechazado; equilibrado de un molde de familia de POLYFORT (`Example_Family_Mold.py`) | `Test/test_runners.py`, `Example_Family_Mold.py` | pasa (6); tubo 1e-16 y 6e-14; frente del canal a 0.5 elementos; masa 1e-15; cavidades simétricas a 5e-16 y tiempos de llenado iguales; molde de familia: tiempos de llenado a 0.34 y 0.60 % del balance, desequilibrio +0.662 / +0.203 s frente a +0.655 / +0.216 s; calor 1.4e-14; equilibrado: la rama de la placa pequeña a 2.77 mm (la otra a 4 mm) llena ambas a 0.568 s |
| Inyección, fase 2b: canal frío (`addRunners(cold=True)`, `Runners._tube_kernel`, `RunnerSystem.advance_temperature`) | tubo con la capa congelada (newtoniano y ley de potencia exactos con el radio libre, disipación = q G, celdas congeladas sin flujo); conducción en un tubo en reposo frente a la serie de Bessel; Graetz con flujo de Poiseuille frente a la integración marchante (`solve_ivp`); tubo adiabático con calentamiento viscoso (T_sal − T_ent = G L / ρ cp); pared a T_melt = canal caliente; filling con el canal frío (más presión, fundido más frío en la entrada, masa); entrada fina que se congela (tiro corto) frente a la misma con la pared caliente | `Test/test_cold_runner.py` | pasa (7); luz libre 2e-16 (ley de potencia 1.4e-6 por la cuadratura); Bessel 1.5e-3 del salto (400 pasos); Graetz 6.5e-3 del salto (depende del paso: 1.4e-2 con τ/10); adiabático exacto (1e-6 de 25.5 K en el esquema); pared caliente igual al canal caliente a 2.6e-5 en presión y 1e-14 en tiempos; canal frío 8.89 frente a 8.40 MPa del caliente; entrada de 0.4 mm con 3e-7 m³/s: tiro corto al 87 % (la caliente llena) |
| Inyección, fase 3 (núcleo): orientación de fibras (`Source/Physics/FiberOrientation.py`, `FolgarTucker`) | cierres lineal, cuadrático e híbrido (contracción, simetría, exactos en el estado isótropo y en el alineado); órbita de Jeffery frente a la ecuación vectorial con `solve_ivp` y regreso tras el periodo 2π(r+1/r)/γ̇; esfera (ξ = 0) frente a su transitorio exacto; avance frente a `solve_ivp` con el cierre híbrido en cortadura; elongación uniaxial y lotes | `Test/test_fiber_orientation.py` | pasa (6); contracción 2e-16 y cerrada 9e-16; Jeffery 4e-9 y vuelta al inicio 4e-9; esfera 3.6e-10; cortadura r = 20, C_I = 0.01: 7e-15 frente a `solve_ivp`, A_xx = 0.907 con la dirección principal a 8° del flujo (40 de deformación); acoplado al llenado en la fila siguiente |
| Inyección, fase 3: fibras en el llenado por capas (`HeleShawFilling.setFibers`, `orientation`, `mean_orientation`) | tira newtoniana de 0.5 mm con C_I = 0.1: las celdas con cortadura suficiente están en el estado estacionario de la ecuación (independiente de γ̇) frente a `solve_ivp`; tensores simétricos de traza 1 y valores propios en [0, 1]; perfil A_xx en el espesor y promedios por espesor y por caudal (traza 1, dirección del flujo); fibras que entran alineadas, celdas congeladas inmóviles | `Test/test_hele_shaw_fibers.py` | pasa (3); estacionario 1.0e-4 (A_xx 0.5546, A_xz −0.1271); perfil r = 10, C_I = 0.005: A_xx 0.38 en el centro y 0.85–0.92 desde ζ ≈ 0.3; celdas congeladas movidas 0 (exacto); tira de 60 nodos con 20 celdas: unos 45 s con `max_strain` 0.2 |
| Inyección, fase 4a: molde (`Source/Physics/Mold.py`, `HeleShawFilling.setMold`, `cool`, `cavity_energy`) | flujo constante sobre un sólido semiinfinito (hexaedros y tetraedros); balance de energía del bloque con convección (CG y LU, pasos de 1 ms a 1 s); la cavidad en reposo sobre un bloque de acero frente a una integración 1D acoplada (volúmenes finitos graduados, `solve_ivp`, con conductancia de contacto); energía de la cavidad (parcialmente llena) más la del molde; llenado de una placa sobre el molde frente a la pared fija | `Test/test_mold.py` | pasa (5); superficie 1.4e-3 de 2 q √(αt/π)/k; balance 4e-14 (CG) y 2e-15 (LU); cavidad sobre el molde 3.1e-3 del salto (pared 70.74 frente a 71.01 °C, superficie del molde 59.55 °C en ambos, centro 171.83 frente a 171.86 °C a 3 s); energía conservada a 1e-12; llenado: presión máxima −2.0 % frente a la pared a 50 °C y superficie del molde de 53 a 73 °C |
| Inyección, fase 4b: ciclo del molde (`Source/Physics/Cycle.py` `MoldCycle`, `Mold.rest`, `HeleShawFilling.cool(until=...)`) | 8 ciclos (cavidad llena, núcleo a 100 °C, molde abierto 3 s al aire) frente a la integración 1D de los mismos ciclos con `solve_ivp` y eventos; balance de energía de cada ciclo; régimen periódico (deriva por debajo de 0.01 °C); molde muy conductor = pared constante y molde pobre más lento; ciclos con llenado real | `Test/test_cycle.py` | pasa (4); tiempos de enfriamiento a 4.7e-3 y superficie al inicio del ciclo a 0.01 °C de la referencia (59.42 frente a 59.43 °C en el ciclo 8; 7.00 → 8.36 s); balance 2.4e-11 del calor (redondeo del contenido del molde); régimen en 26 ciclos con la superficie en 62.97 °C y el modo que decae a 0.778 por ciclo (cambio de energía del último ciclo 1.5e-3 del calor); molde conductor 6.56 s frente a 6.44 s con la pared constante, molde pobre (k = 1) 14.26 s; llenado real: la superficie sube 40 → 55.7 °C en 6 ciclos, el enfriamiento 6.75 → 7.7 s, la presión máxima 1.91 → 1.80 MPa pero con un ruido de 2 % de un ciclo a otro (1.80, 1.80, 1.84, 1.82, 1.80) por los lotes del frente |
| Inyección, fase 4c: canales de refrigeración (`Source/Physics/Cooling.py` `Channel`, `Mold.addChannel`, `Source/Pre_processing/MoldMesh.py` `block_with_channels`) | Gnielinski (a mano: 79.49 con Re = 10⁴, Pr = 7), Nu laminar 3.66 y continuidad en la transición, Dittus–Boelter; refrigerante marchado con la exponencial exacta (1, 7 y 100 estaciones) frente a la fórmula y a `solve_ivp`; bloque con orificio mallado con gmsh (grupos, áreas, volumen); bloque estacionario con 100 W: el refrigerante toma el calor y el doble de caudal lo calienta la mitad; ciclos de una cavidad sobre el bloque con canal | `Test/test_cooling.py` | pasa (5); Gnielinski 1e-14; marcha 1.3e-13 y 1.5e-12 frente a `solve_ivp`; malla de 1183 nodos con área de la cavidad 400.0000 mm² (1e-9), orificio 0.9916 de π d L y volumen 1.0015 del exacto; estacionario: 100.0000 W frente a 100 (1e-4), calor del refrigerante frente al `heat_out` del molde 7e-11, superficie 136.98 °C con 0.03 kg/s y 121.01 °C con el doble; ciclos: 11 hasta 0.01 °C, enfriamiento 5.85 s, superficie 33.72 °C, salida 25.09 °C, balance 3.4e-12 |
| Inyección, fase 5a: sólido elástico 3D con deformación inicial (`Source/Physics/Elasticity.py`) | parche de tracción uniaxial en tet4, tet10, hex8 y hex27; placa libre con deformación inicial lineal en el espesor (se curva como un paraboloide sin tensión alguna: exacto con los elementos cuadráticos); la misma placa sujeta por rodillos (σ = −E ε*/(1−ν): exacto con ε* lineal y de segundo orden con ε* cuadrática); tira bimetálica de Timoshenko (equilibrio de fuerza y momento de las dos capas y fórmula cerrada) | `Test/test_elasticity.py` | pasa (4); parche 1e-15 en desplazamiento y tensión; placa libre 4e-12 en desplazamiento y 4e-12 en tensión (curvatura 0.02000 frente a b = 0.02); placa sujeta con ε* lineal 6e-14 y con ε* cuadrática 0.45 → 0.11 → 0.028 (tet10) y 0.21 → 0.052 → 0.013 (hex27) con 2, 4 y 8 capas (orden 2); bimetal 1.67372 1/m frente a 1.67372 (equilibrio y Timoshenko), diferencia 6e-10 |
| Inyección, fase 5b: alabeo de una placa desde T(z) (`Source/Physics/Warpage.py`) | enfriamiento de la columna de dos caras a temperaturas distintas frente a la serie de la placa; contracción isótropa del PVT de Tait ((1 + ε)³ = v(T_amb)/v(T)); la placa como sólido hex27 con una capa de elementos por celda, curvatura frente a k = ∫ε z dz / ∫z² dz; simetría (el perfil simétrico no se curva, el espejo se curva al revés); cadena completa (fundido a 230 °C enfriado entre mitades del molde, expulsado con el núcleo a 130 °C y enfriado a 25 °C) | `Test/test_warpage.py` | pasa (4); serie 1.4e-3 de la diferencia inicial; ε* de POLYFORT de 0 (25 °C) a −0.91 % (130 °C) y −4.97 % (230 °C), razón de volumen 1e-16; curvatura 8.6e-6 de la fórmula (−3.9898 frente a −3.9899 1/m), espejo +3.9899, perfil simétrico 3.5e-5; cadena: mitades a 60/60 °C sin alabeo (1e-6 mm), a 40/80 °C k = −1.616 1/m y esquinas +1.050 mm, a 30/90 °C k = −2.461 1/m y +1.599 mm (60 × 40 × 2 mm, E = 1.5 GPa, ν = 0.38; sin datos medidos) |
| Inyección, fase 5c: fibras anisótropas en el alabeo (`Source/Physics/Micromechanics.py`, `Warpage.fiber_layers`, `laminate_response`, `PlateWarpage.set_layers`) | tensor de Eshelby del esferoide (esfera y cilindro, reciprocidad, isotropía transversal); Mori–Tanaka frente a lo que reproduce exactamente (cotas inferiores de Hashin–Shtrikman de K y G con esferas; módulo de cortadura axial y transversal y módulo de volumen en deformación plana de cilindros alineados; regla de mezclas de E1); promedio de orientación con A y A4 frente al promedio directo de un conjunto discreto de orientaciones (exacto con sus momentos) y el estado isótropo; contracción del compuesto (Rosen–Hashin) y su orientación promediada; placa laminada con fibras que cambian de dirección en el espesor frente a la teoría clásica de laminados; cadena completa con la orientación de una cortadura | `Test/test_micromechanics.py` | pasa (6); esfera 0 y cilindro 3e-9 en Eshelby, reciprocidad 1e-16; HS 2e-16, extremos c = 0 y 1 2e-16, cilindros 5e-10, E1 10.673 GPa frente a 10.665 de la regla de mezclas (7e-4), E1 de 2.2 a 10.6 GPa de r = 2 a 200; promedio discreto 2e-16 y cierre híbrido 4.2 % con λmáx = 0.89; contracción longitudinal igual a Schapery con coeficientes de Poisson iguales (−0.2886 %) y 3.7 % por encima con los de PP y vidrio; laminado 7e-4 de la teoría (curvaturas −0.704 y −2.326 1/m en x e y); cadena con fibras: contracción media −0.14 % en x (flujo) y −0.63 % en y, frente a −0.43 % isótropo; con mitades a 40/80 °C k = (−0.293, −1.765) 1/m con fibras y (−1.146, −1.146) sin ellas |
| Inyección, fase 5d: alabeo de piezas CAD (`Source/Physics/PartWarpage.py`, `Elasticity` con rigidez por punto de Gauss, `Micromechanics.oriented_materials`, `examples/Example_Warpage_Box_STEP.py`) | punto más cercano de las pieles (algoritmo de Ericson) frente a todos los triángulos; contracción uniforme de un cuerpo libre de forma cualquiera (la caja con nervio desde su STEP, malla tet10 y material muestreado de las columnas de las pieles) sin tensión alguna, isótropa y con fibras alineadas; placa STEP con columnas distintas en las dos pieles frente a la fórmula del perfil del espesor entero; paredes finas más frías que las gruesas tras el enfriamiento | `Test/test_part_warpage.py` | pasa (4); punto más cercano 1e-16 en casos conocidos y 0 frente a todos los triángulos (260 526 puntos de Gauss, 98.0 % a menos de medio espesor de una piel); caja con nervio de 37 224 nodos: desplazamiento 4.1e-12 y tensión 1.9e-12 con material isótropo, 1.4e-12 de E ε con fibras alineadas; placa: curvatura (1.842, 1.839) 1/m frente a 1.863 (1.3e-2) y el espejo −1.839; enfriamiento 4.1 s: núcleo a 129 °C en la base de 2 mm, 90 °C en las paredes de 1.5 mm y 55 °C en el nervio de 1 mm. Ejemplo de la caja con llenado real (18.38 cm³, canal frío, fibras, 41 699 nodos): desplazamiento máximo 0.227 mm con fibras y 0.292 mm isótropo, tensión de von Mises hasta 20.9 y 12.9 MPa (sin medidas) |
| Inyección, fase 5e: dos mitades del molde a temperaturas distintas (`PartWarpage.face_temperatures`, `opposite`, `cool_paired`, `node_normals`) | las dos pieles de cada pared emparejadas por los enlaces del dominio dual: la columna del espesor entero es la de la piel opuesta (en el punto enlazado) invertida seguida de la propia, enfriada entre las dos temperaturas de cara y cada piel se queda con su mitad; la placa STEP con el molde a 40 y 80 °C frente a una sola columna con `cool_columns` y frente a la fórmula de la curvatura; la caja con nervio con las mitades iguales igual al enfriamiento simétrico y con 40/80 °C más alabeo | `Test/test_part_warpage.py` (+3) | pasa (7); placa: 291 nodos enlazados por piel y ninguno sin enlace, diferencia con la columna única 1.7e-12 °C, paredes a 85 y 47 °C y núcleos a 130 y 127 °C, curvatura (−1.619, −1.627) 1/m frente a −1.630 (7e-3) y con mitades a 60/60 °C (0.0017, −0.0068) 1/m (4e-3 de la anterior, ruido de los tetraedros); caja con nervio: mitades iguales frente al enfriamiento simétrico 5.7e-14 °C, con 40/80 °C paredes a 83 °C (piel interior) y 45 °C (exterior) con 663 y 802 nodos enlazados, desplazamiento máximo 0.220 → 0.532 mm; en el ejemplo con llenado real y fibras (`examples/Example_Warpage_Box_STEP.py`) 0.227 → 0.538 mm y tensión de von Mises 20.9 → 22.3 MPa (sin medidas) |
| Inyección, fase 5f: la matriz desde el PVT del compuesto (`Micromechanics.isotropic_shrinkage_coefficients`, `Warpage.fibre_volume_fraction`, `PartWarpage.set_material(pvt_is='composite', fibre_alpha=...)`) | la ley PVT de la biblioteca es la del grado con fibra: la deformación de la matriz es la que, con este mismo modelo (Mori–Tanaka y Rosen–Hashin) y fibras al azar, da la contracción que mide la ley, eps_m = (eps_c − b eps_f)/a (a + b = 1; a = parte de la contracción de la matriz que conserva el compuesto); la fracción de volumen sale de la de masa y del volumen específico del compuesto; una placa STEP a 130 °C con fibras al azar se contrae lo que dice la ley | `Test/test_micromechanics.py` (+1) y `Test/test_part_warpage.py` (+1) | pasa (7 y 8); c = 0.1331 con 30 % de vidrio en masa, a = 0.7042 y b = 0.2958; a 230 °C el compuesto se contrae un 4.97 % (14.2 % en volumen) y la matriz un 7.01 % (19.6 %); las fibras al azar reproducen la ley a 4.2e-16; densidad de la matriz 913 kg/m³ (polipropileno); con fibras alineadas −1.14 % a lo largo y −7.64 % a lo ancho; placa a 130 °C: ley −0.9052 %, como compuesto −0.9052 % con tensión 4.6e-13 y leída como matriz −0.6529 % (0.721 de la ley, con a = 0.704); ejemplo de la caja (llenado real): desplazamiento máximo 0.307 mm con fibras orientadas y 0.293 mm con fibras al azar, von Mises 28.7 y 20.6 MPa, y 0.761 mm con las mitades del molde a 40/80 °C (antes, con la ley como matriz: 0.227, 0.292 y 0.538 mm) |
| Soplado S1: membrana axisimétrica hiperelástica (`Source/Physics/Membrane.py`, `AxisymmetricMembrane`) | inflado por volumen con la presión como multiplicador; tubo con z fija (deformación plana) frente a p R₀/(μH) = 1 − λ⁻⁴; esfera neo-Hookeana cerrada frente a 2(λ⁻¹ − λ⁻⁷) de λ = 1.05 a 3, pasando por el máximo; máximo de presión frente a λ = 7^(1/6); esfera de Mooney–Rivlin (C₂/C₁ = 0.1) con máximo y mínimo; Laplace σ = pa/(2h), espesor H/λ² y material conservado | `Test/test_membrane.py` | pasa (5); tubo a redondeo (p 9e-11, r y h 5e-13, line2 y line3); esfera: error máximo de p con 8, 16 y 32 elementos 1.9e-2, 4.8e-3, 1.2e-3 (line2, orden 2.00) y 2.5e-5, 1.6e-6, 9.7e-8 (line3, orden 4.00), Newton ≤ 8 iteraciones por paso; máximo en λ = 1.38311 (exacto 1.38309) con p R₀/(μH) = 1.23946 (exacto); Mooney–Rivlin 1.5e-6 hasta λ = 6; Laplace 3e-6, espesor 1.4e-5 (polos incluidos) |
| Soplado S2: molde con adherencia (`MoldProfile`, `AxisymmetricMembrane.inflate_into`, `TensionField`, `plane=True`) | distancia con signo a un perfil; energía relajada de las arrugas (igual a la ley tensa, uniaxial sin tensión a través de las arrugas, nula floja; tubo desinflado con la fracción residual); lámina de 100 × 1 mm en deformación plana soplada en una caja de 25 mm frente a la solución exacta de adherencia (arco libre de estiramiento uniforme: fases de contacto en el fondo y en la esquina, integradas con `quad`); esfera en esfera concéntrica (λ = 2.5); esfera en cilindro de 2R₀ × 5R₀ hasta el 98 % | `Test/test_membrane.py` | pasa (5 de S2); caja: presión del primer contacto 2.6e-5 y espesor lejos de las esquinas 7.2e-3, 2.3e-3, 1.2e-3 con 32, 64, 128 elementos (mediana 1.6e-4); en las esquinas, donde h → 0 como ρ^(1−4/π), hasta 4.6e-2; paso de volumen 3 veces mayor: 4e-9 H; esfera en esfera: contactos en 2.6e-6 del volumen, p 2.4e-6, h 8e-6; esfera en cilindro: el ecuador toca primero, h → H/4 (4.8e-3, 1.2e-3, 2.9e-4), polos 0.15661, 0.15382, 0.15311 H (orden 1.98), paso de volumen 0.1 frente a 0.03: 3e-10 H. **No pasa** el tubo sujeto en los dos extremos con la ley hiperelástica: tras el contacto central los cuellos saltan (sin equilibrio cercano); con la ley viscoelástica de S3 sí |
| Soplado S3: fundido viscoelástico en el tiempo (`ViscoelasticLaw`, `ViscoelasticMembrane.blow`, `GasSupply`, `WallThermal`) | esfera de Maxwell y de Giesekus (α = 0.3) con solvente bajo una rampa de presión a 4 kPa frente a su EDO (`solve_ivp`, Radau); límite elástico (λ = 1e12 s) frente a la pared neo-Hookeana; gas de la línea (4 kPa, restricción, volumen muerto) frente a la EDO con los moles; columna de calor de 1 mm (aire de soplado y molde) frente a líneas de método con 400 celdas; tubo sujeto en los dos extremos (el caso que S2 no sigue) soplado a 0.2 MPa, con y sin calor (Arrhenius, 10 capas) | `Test/test_membrane.py` | pasa (5 de S3); esfera: error de λ con dt 0.04, 0.02, 0.01 s de 4.2e-2, 1.9e-2, 9.0e-3 (orden 1.07–1.17, Euler implícito); límite elástico 6e-10; gas: λ 3.3e-4 y p 1.8e-3 con dt 0.01 (la mitad que con 0.02); columna: 0.76, 0.20, 0.06 °C con 5, 10, 20 celdas (orden 1.7–1.9), balance de energía 6e-16; tubo: todo en el molde, primer contacto en el centro, espesor del centro 0.38557 y 0.38661 H con dt 2 y 1 ms; con calor, el centro a 4 s 38.15 °C frente a 38.16 °C de una columna sola de su espesor desde su contacto, los extremos sujetos a 193.5 °C. Sin cristalización ni calor latente, molde a temperatura fija |
| Soplado S4: parison (`FreeSurface.AnnularFreeSurface`, `Pre_processing/AnnularDie.py`, `Physics/Parison.py`) | hinchamiento newtoniano en dado anular (hueco 2, refinado 0.05 en los dos bordes): flujo tapón; anillos delgados de radio medio 21, 41 y 81 frente a la ranura plana con el mismo refinado; Ri/Ro = 2/3 con el extrudado doble; descuelgue newtoniano frente a λ = 1/(1 − Kτ(t − τ)) y su integral; rotura a Kt²/4 = 1; límite elástico (equilibrio de cada rebanada) y Maxwell rápido frente a newtoniano; hueco programado de 1.5 a 2.5 mm, paso a la membrana y soplado en un cilindro | `Test/test_parison.py` | pasa (8); tapón 3e-15; ranura plana 1.19442, anillos 1.18323, 1.18848, 1.19227 (diferencia 1.1e-2, 5.9e-3, 2.2e-3), radio medio +0.31 a +0.42 semihuecos (sin referencia); Ri/Ro = 2/3: espesor 1.16603, diámetro exterior 1.06956, interior 1.02132, cambio con el extrudado doble 2.5e-4; descuelgue: errores de λ 1.6e-3, 7.8e-4, 3.9e-4 con dt 0.04, 0.02, 0.01 (orden 1), volumen a redondeo; rotura entre 0.95 y 1.05 del tiempo exacto; elástico 5e-12; Maxwell rápido 1.2e-5; volumen de la membrana frente al parison < 1e-4; parison soplado: todo en el molde, material a redondeo. Sin referencia publicada del hinchamiento anular |
| Soplado S5: membrana 3D (`Source/Physics/Membrane3D.py`, `MoldSurface`, `Pre_processing/MembraneMesh.py`) | distancia con signo a un molde de triángulos (también de triángulos largos); octante de esfera con el límite elástico del fundido por volumen, de λ = 1.05 a 3; esfera viscoelástica (Maxwell y Giesekus α = 0.3) frente a su EDO; tubo en deformación plana soplado en un prisma cuadrado frente a la solución exacta de adherencia, h = H (R₀/ρ)(ρ/a)^(4/π); esfera en esfera concéntrica de facetas; esfera viscoelástica en un cilindro, octante 3D frente a axisimétrico | `Test/test_membrane3d.py` | pasa (6); esfera: 4.2e-2, 1.1e-2, 2.7e-3 con triángulos de 3 nodos (orden 2.0) y 6.0e-4, 4.1e-5, 2.6e-6 con los de 6 (orden 3.9); EDO 1.05e-2 con dt 0.01 (como el axisimétrico); prisma lejos de las esquinas 9.8e-3, 2.4e-3, 7.3e-4 con 8, 16 y 32 elementos (orden 1.7–2.0); esfera en esfera: p del primer contacto 5e-4, espesor 2.8e-3; cilindro: mediana 1.2e-2 (0.3 % con la malla fina), ecuador 1.6e-2 (0.13 % con 561 nodos), polo 1.5e-2 (0.3 % con 561 nodos; un molde con un agujero en el eje lo estropeaba); paso del parison a 3D: material 1.6e-6, conformación 4e-7; salida VTK. tubo sujeto en los dos extremos (10 × 2 elementos): todo en el molde, centro 0.384 frente a 0.386 H, 70 % central 2.6e-2 (1.4e-2 con 20 × 4) y simétrico alrededor; junto a las mordazas el 3D se aparta (9 %), donde la pared se tiende comprimida sobre las tapas; pellizco (el anillo de abajo llevado a la costura con 5 kPa de aire de soporte, luego soplado): anillo a 40 mm redondo a 2.7 % al cerrar, todo en el molde, material a redondeo, a 25 mm la pared 7.9 % más gruesa a lo largo de la costura que a través, a 50 mm simétrica (0.15 %) |
| Soplado S6: contracción y alabeo al expulsar (`Source/Physics/WallWarpage.py`) | la pared axisimétrica como sólido delgado de hex27 (un cuarto con simetría) con la contracción isótropa de cada capa; contracción uniforme; cilindro de 100 mm, radio 20 mm, pared 1 mm con la temperatura lineal a través de la pared (100 → 60 °C, 1000 celdas) frente a la flexión impedida E(ε̄ − ε)/(1 − ν); tubo soplado con calor y expulsado a 4 s | `Test/test_wall_warpage.py` | pasa (3); uniforme: desplazamiento 7e-11, tensión 2e-11; cilindro: aro 8.4e-3 y axial 9.7e-3 de E α ΔT/(2(1 − ν)) en los puntos de Gauss a media longitud, radio medio 7.6e-3 (el resto, del orden de h/R y del alargamiento de los elementos; no baja con más capas ni celdas); tubo: simétrico a 1e-11, radio entre las contracciones de sus capas. Sin contracción por orientación ni cristalización |
| Soplado S6: cristalización de la pared, orientación, tensiones en el molde y pared 3D (`WallWarpage.history`, `WallWarpage3D`, `WallThermal(kinetics, latent)`) | columna adiabática a 115 °C con el PEAD típico; pared de orientación uniforme (4, ½, ½), recuperación 0.3; todas las capas sólidas con el molde sujetando la mitad del enfriamiento frente a la solución libre; cilindro de 20 mm y pared 1 mm enfriado desde el molde, sólido bajo 120 °C y expulsado a 0.8 s, frente a la pared delgada por capas en 1D; tubo de PEAD soplado, 3 s en el molde y 20 s al aire; 3D: octante de esfera, lámina estirada a 30° sin planos de simetría, cilindro en un cuarto de tet10 frente al axisimétrico | `Test/test_wall_warpage.py` | pasa (11); X 7e-16 y energía 2e-15; orientación 2e-11; historia frente a la libre 1e-10; capas en el molde: aro y axial 2.3 % de E α (T_s − T_sala)/(1 − ν), radio 0.5 % (el resto, del orden de h/R); tubo de PEAD: aro 3.6 % y axial 3.9 %, con el 5 % de la orientación aro 4.4 %; 3D: 1e-11, 1e-12 (historia 1e-9), radio 2e-5 y tensiones 1.9 % |
| Ecuación de estado (Tait de dos dominios) y su ajuste | ramas fundido y sólido; ajuste de datos sintéticos con 0.02 % de dispersión; ajuste de medidas reales (PP con 30 % de fibra de vidrio, 560 puntos de 0.1 a 200 MPa y 20 a 280 °C) | `Test/test_compressible.py`; `Fitting.fit_tait` | ramas 1e-12; sintético: error 0.058 %, transición a 0.37 K; medidas: rms 0.036 % (fundido 0.017, sólido 0.013, transición 0.08 %), máximo 0.43 %, T_t = 180.7 °C + 0.17 K/MPa |
| Flujo compresible (`ff.setDensityLaw`) | tangente (también la parte temporal sola, y con Cross y Cross–WLF); densidad constante = grad-div con γ = −2/3 μ; canal estacionario frente a lubricación (ρ +27 %); empaque frente a la serie de la difusión de presión; calentamiento por compresión | `Test/test_compressible.py` | tangente ≤ 3.2e-9; grad-div 1e-14; canal 1.4e-4 de p_in, caudal másico entrada = salida a 1e-6; empaque 1.2e-3 a 1.2e-4 (Q9 y T6); calentamiento 4e-5 |
| Superficie libre: hinchamiento newtoniano | método de la línea de corriente; plano frente a 1.190 ± 0.002 (Tanner 2002, en arXiv:1408.5167; publicados 1.184–1.200); axisimétrico frente a ≈ 1.127 (fuente secundaria); flujo tapón | `Test/test_free_surface.py`, `Test/manual/die_swell.py` | plano 1.19112, 1.18907, 1.18786 (borde 0.025 a 0.00625 H), orden ≈ 0.8, extrapolado ≈ 1.186 (el elemento singular de Georgiou y Boudouvis da 1.1863); axisimétrico 1.13356, 1.13063, 1.12883; tapón 1e-13; 11–13 iteraciones |
| Superficie libre: hinchamiento viscoelástico | Giesekus α = 0.2, β = 1/9, Wi = λU/H hasta 3; límite newtoniano; tres mallas | `Test/manual/die_swell_ve.py`, `Example_Die_Swell.py`, `Ejemplo_Hinchamiento_Extrudado.ipynb` | B − B_newt ∝ Wi a Wi bajo (dB/dWi ≈ −0.45); mínimo 1.150 cerca de Wi = 0.25 y luego casi lineal, 1.371 a Wi = 3 (malla 0.025): la tendencia publicada, sin tabla de referencia; incertidumbre de malla 0.2–0.3 % |
| Superficie libre 3D (`FreeSurface3D`): hinchamiento de dados de sección cualquiera, newtoniano | línea de corriente por columnas de nodos de una malla extruida; cuarto de dado hex27; dado redondo frente al axisimétrico (≈ 1.127, fuente secundaria) | `Test/test_free_surface_3d.py`, `examples/Ejemplo_Hinchamiento_Extrudado_3D.ipynb` | redondo: radio 1.140, 1.134, 1.132 con 5.9 k, 15.8 k y 34 k nodos (0.4–1.2 % sobre 1.127), igual en y y z a 1e-3; cuadrado simétrico a 1e-6; flujo tapón sin hinchamiento (5e-15); caudal por la superficie ≤ 1e-3. Rectangular sin referencia (6:1 dio 1.24 en el espesor, sin validar); viscoelástico 3D (Giesekus, 90 k incógnitas): B = 1.142, 1.152, 1.188 a Wi = 0.01, 0.25, 0.5 frente a 1.126, 1.130, 1.169 del axisimétrico 2D (mismo desfase que el newtoniano; solo hasta Wi = 0.5; un proceso largo agota la memoria, se reparte con `--save-dir`/`--load`); sección estrellada y toda la frontera libre |
| Posprocesado (`Source/Post_processing/`, `model.post`) | `Result` y `plot` en 1D, 2D (Q4, T3, axisimétrico) y 3D; muestreo, perfiles, integrales y flujos frente a campos lineales y cuadráticos exactos (Q4, T3, Q9, T6, hex8, tet4, axisimétrico con 2π); campos derivados (rotación rígida, cizalla simple, radial axisimétrico, espín 3D, Poiseuille); animación GIF; informe por dimensión y física | `Test/test_post_plot.py`, `test_post_analysis.py`, `test_post_animation.py`, `test_post_presets.py`, `test_post_report.py` | pasan (7, 7, 7, 6 y 5); Poiseuille: caudal por la salida 2/3 a 2 %, vorticidad a 25 % del pico con 8 elementos y `shear_rate` derivado = el del solver; MP4 solo probado en su ruta de error (falta `imageio-ffmpeg`) |
| Viscoelástico no isotermo | tangente con d/dT y calentamiento, plano y axisimétrico, con y sin DEVSS-G; T uniforme = isotermo con λ·a_T; Couette con calentamiento y viscosidad en T frente a `solve_bvp` (a_T del centro 0.51) | `Test/test_viscoelastic_thermal.py` | tangente ≤ 2.4e-10; isotermo 1e-15; Couette orden 1.93–2.02 en T, u, τ_xy y τ_xx (Q9 y T6) |
| Ajuste de parámetros (`Source/Physics/Fitting.py`) | datos sintéticos de parámetros conocidos, exactos y con 2–3 % de dispersión: Cross–WLF, factores a_T y WLF/Arrhenius, espectro de Maxwell, α de Giesekus y ε de PTT, y la cadena completa sobre un espectro ancho | `Test/test_fitting.py`, `Example_Fit_Rheology.py` | exactos: 1e-6 o mejor; con ruido, dentro de 4σ; cadena: log a_T a 0.013, η0 a 2.2 %, espectro 2.5 % rms, α 0.273 ± 0.023 (0.3) |
| PTT (lineal y exponencial) | ecuación de `b`; viscometría (N₁ = 2λτ²/μ); extensión frente a `solve_ivp`; corte y extensión transitorios; tangente plana y axisimétrica | `Test/test_slip_ptt.py` | 1e-11; 1e-6; orden 2 en el tiempo; 1e-7 |
| Cuerpos rígidos superpuestos (`Source/Physics/MovingBody.py`, `docs/fisicas/dominios_moviles.md`) | Couette con un disco inmerso que gira; perfiles de Booy de 1–3 filetes autolimpiantes; pieza girada = geometría girada; marcha transitoria = estacionario en la posición final; barrido cuasi-estacionario de un rodete; rotor 3D; PSPG con la penalización en una sección de doble husillo | `Test/test_moving_body.py`, `examples/Example_Twin_Screw_2D.py` | par al 2.5 % → 1.2 % (P1, primer orden), 1.8 % (Taylor-Hood); contacto de perfiles ≤ 2e-3 R; 1e-8; 2 %; trabajo de la presión 33 % → 18 % de la potencia (antes 41 % → 46 %), potencia a 9 % de Taylor-Hood |
| Análisis de mezcla (`Source/Post_processing/Mixing.py`, `docs/fisicas/analisis_mezcla.md`) | trayectorias y líneas materiales en rotación, cizalla y elongación exactas, también en 3D; campo periódico en el tiempo; RTD de Poiseuille con partículas de entrada ponderadas por caudal; medidas de segregación; tanque con rodete móvil | `Test/test_mixing.py`, `examples/Example_Twin_Screw_Mixing_2D.py` | 1e-6 en trayectorias y ln λ; tiempo medio 1.993 frente a V/Q = 2, mínimo 1.3328 frente a 4/3, F(t) a 0.03; ninguna partícula perdida ni atrapada en el tanque |
| Calor con piezas móviles (`Source/Physics/MovingBody.py`, `docs/fisicas/calor_piezas_moviles.md`) | cilindro inmerso de otro material; Couette con calentamiento viscoso, pieza sin atemperar y atemperada; mancha caliente que gira con la pieza (BDF2 y Crank–Nicolson); tangente acoplada; medias del período de un cilindro y de un rodete; holgura de los perfiles de Booy | `Test/test_moving_heat.py`, `examples/Example_Twin_Screw_Heat_2D.py` | primer orden (1.95 % → 0.89 %, 1.85 % → 0.83 %); calor = potencia del par a 2e-4; medias: calor que sale = generado a 1e-9; tangente 3e-10 |
| Extrusora y condiciones periódicas (`Source/Physics/Extruder.py`, `Model.addPeriodic`, `docs/fisicas/extrusora.md`) | canal periódico con salto de presión; sector de Couette con periodicidad girada; canal desarrollado de un husillo frente a Tadmor; fuga sobre el filete frente al arrastre y la lubricación; balance de energía (newtoniano y ley de potencia); holgura de cresta de un rotor de Booy y potencia de un par de husillos frente a mallas ajustadas | `Test/test_extruder.py`, `examples/Example_Single_Screw_Channel.py`, `examples/Example_Twin_Screw_Gaps_2D.py` | Q4/T6 exactos; 7e-5; Tadmor −6.3e-3 → −1.6e-3 (segundo orden); fuga a 3 % y 5 %; balance 1e-9; caudal de la holgura a 3 % de la lubricación, par −2.2 %; potencia −9.2/−5.5/−3.8 % (primer orden) |
| Extrusora 1D de plastificación (`Source/Physics/Plasticating.py`, `docs/fisicas/extrusora.md` §7) | Janssen en sus dos límites; tapón de Darnell–Mol frente a un balance de fuerzas con vectores y a la exponencial; lecho sólido de Tadmor en canal constante y cónico frente a sus formas cerradas; película frente a una integración numérica; canal de fundido 1D frente a `ScrewChannel`; punto de operación y avisos | `Test/test_plasticating.py`, `examples/Example_Plasticating_Extruder.py` | 1e-12–1e-6 en las formas cerradas; 2.1e-3 del caudal de arrastre frente al 3D; presión en la punta = cabezal a 1e-6 |
| Marco rotatorio con inercia, MRF/SRF (`Source/Physics/RotatingFrame.py`, `ff.addRotatingFrame`, `docs/fisicas/marco_rotatorio.md`) | sólido rígido; Couette en el marco inercial, con una zona MRF que corta la holgura y en SRF; solución manufacturada con Coriolis; pala inmersa en reposo en el marco frente a mallada; correlaciones de Nagata y Kamei; número de potencia de una pala 3D | `Test/test_rotating_frame.py`, `examples/Example_Stirred_Tank_MRF.py` | Couette en los tres marcos 4.4e-4 (segundo orden); manufacturada orden 2.2 (P1) y 3.6 (Taylor-Hood); pala inmersa −1.8 %; Np = 57.6 a Re = 1 frente a 54.7 (Nagata) y 56.8 (Kamei) |
| Malla 2D frente a referencia | coordenadas y conectividad iguales a `2DFEM.py` | comprobación manual | igual |

Para reproducir todo: ver la sección «Pruebas» del [README](../README.md).

## 2. Qué no está validado o está incompleto

### Ruta antigua por elemento: retirada
La ruta por elemento con JAX (`Physics.py`, ramas de `core.py`, `basisFunctions` con sympy y las funciones 1D de JAX)
se eliminó en la Etapa 6c (-1065 líneas). Los límites que tenía (un nodo Newton por elemento, nodos interiores contados
varias veces) ya no existen. Las BC Newton/Neumann actúan solo sobre facetas del contorno: una BC en un nodo interior
lanza `ValueError` en lugar de contarse varias veces.

### Transporte de especies (`MassTransfer.py`, clase `mt`)
- Ahora usa la base multifísica (`build_system`, `System`, `PointwiseLaw`) y está validado (ver sección 1).
  `MassTransferSimulation.py` pasó de ~49 s a ~0.3 s.
- Corrección de comportamiento: la ruta antigua no lineal **ignoraba `setDiffusivity`** (usaba difusividad 1 para todas
  las especies). La nueva respeta la de cada especie, así que los resultados del ejemplo cambian. Con difusividades
  iguales a 1 la diferencia con la ruta antigua es de 0.09 sobre valores de ~20 (10 elementos), por evaluar la reacción
  en los puntos de Gauss en lugar de interpolar tasas nodales.
- La velocidad de convección es `physics.vel` (antes había una constante `u = 0.01` en la ruta lineal y `vel = 1` en la
  no lineal).
- La temperatura como campo en la ley de Arrhenius y el calor de reacción ya están (ver «Acoplamiento calor-masa»).

### Limpieza hecha en la Etapa 5 y lo que queda
Se eliminó el código muerto y los imports sin uso (`Source/` pasó de 3463 a 2763 líneas, -20 %):
- `Solvers.py`: `fixPointSolver`, `createNonlinearSystem`, `callBackFunc`, `updConvergencePlot`, `assembleNonlinearSystem`.
- `Physics.py`: toda la ruta por lotes con `jax.vmap` (`get_batched_*`, `build_batched_*`, `_batched_*`), `Grad`,
  `stabilization`, `aux_getTangentMatrix` y el código comentado.
- `core.py`: `assembleResidualVector`, `build_batched_inputs` y las funciones `contributions_determination*`.
- `Mesh.py`: `generate1DMesh`. `BasisFunctions.py`: `addStab`.
- Imports sin uso en todos los módulos (`numba`, `joblib`, `progress`, `numdifftools`, `scipy.linalg`, ...).

Bloque 0 del plan de limitaciones (2026-11-29, `docs/PLAN_LIMITACIONES.md`): `ht.Pe` y `mt.Pe` eliminados (no se usaban), `ht.setSource`,
cabecera de `MassTransfer`, `Darcy.setViscosity` con `TypeError` claro, `Mesh.checkBoundaries` con error explícito fuera de 1D, imports sin uso
de `MoldFilling` y `Solvers` quitados, scripts exploratorios movidos a `Test/manual/`, campos repetidos detectados al construir `CoupledPhysics`
y atributos homónimos entre partes rechazados (`Test/test_coupling.py`, 14 pruebas).

Bloque 1 del plan de limitaciones (2026-11-29): tensor de difusión constante por especie (`mt.setDiffusivity('A', D)`, orden 2), suelo suave de la reacción (`0.5(c + sqrt(c² + 4ε²))`, tangente nunca nula) y `ht.setHeatCapacityLaw` (ρCp(T) transitorio y convectivo, frente a método de líneas y `solve_bvp`): `Test/test_transport_extensions.py` (11 pruebas).

Bloque 2 del plan de limitaciones (2026-11-29): Darcy cuadrático (ya funcionaba; T6/Q9 dan orden 3.8 en p y 2 en la velocidad), `setPermeabilityLaw(κ(p))` con Newton frente a la solución 1D de Kirchhoff, y `outflow(aristas)` conservativo (1e-12) frente a la velocidad nodal, que pierde hasta 5 %: `Test/test_darcy_extensions.py` (5 pruebas).

Bloque 3 del plan de limitaciones, en parte (2026-11-29): ajuste con datos medidos de hojas de fabricantes (8 curvas de viscosidad y la tabla pVT del PP 30 GFC K1079, `Test/data/fichas/`): Cross-WLF a 0.0–1.9 % de rms (PS ECO 9 %, su propia dispersión), error al predecir una temperatura omitida de 0.5 a 7 % (25 % en el PS ECO), Tait a 0.036 % reproduciendo el JSON del repositorio; `fit.warnings` (sin meseta newtoniana, menos de 60 K, desviación mayor que el valor), `bootstrap=N` y `eta_band` (cobertura 92 % con nivel 90 %), `CrossWLF.gamma_min_for`, avisos por debajo de T* y por D3 (presión absoluta): `Test/test_fitting_datasheets.py` (6 pruebas). Después, en el mismo bloque: paredes de simetría y deslizamiento en cualquier dirección (canal inclinado exacto a 1e-14 en 2D y 3D, giro de la malla = giro de la solución a 1e-14, ley de potencia a 1e-9): `Test/test_oblique_walls.py` (5 pruebas). Medido y dejado como decisión: el arranque desde newtoniano no ayuda (32–47 iteraciones frente a 31 desde reposo) y Newton converge desde reposo con Cross-WLF realistas (3–18 iteraciones); el calor latente del Tait ya comparte la X con la densidad en Hele-Shaw y en el soplado, y en la física general sería una física nueva.

Bloque 4 del plan de limitaciones (2026-11-29): flujo compresible axisimétrico (`div u` con `u_r/r` y el término de aro en la ecuación radial): tubo estacionario frente a lubricación (3.7e-5), empaque frente a la serie de difusión (2e-3 a 2e-5), densidad constante = grad-div (1e-15) y tangente: `Test/test_compressible.py` (9 pruebas); el 3D ya estaba probado. Newton con τ congelada: 4, 6 y 9–10 iteraciones a Re = 10, 100 y 400, y mensajes de error de `setVelocity` y `rho = 0`: `Test/test_flow_limits.py` (2 pruebas).

Bloque 5 del plan de limitaciones (2026-11-29): transporte turbulento de calor y especies (`setTurbulentTransport`, Pr_t y Sc_t): canal con flujo de calor uniforme frente a Kader (1981), 4.1–11.1 % fuera de la zona amortiguadora con SA y 10.2 % con SST, calor = especies a 6e-14; constantes de SA y SST como parámetros (`setConstants`; κ de 0.41 a 0.37 sube U_c⁺ en 1.55 frente a 1.58 de la ley logarítmica); aviso de `coupleFlow` olvidado; distancia a pared con aristas cuadráticas muestreadas (5.0e-3 a 5.3e-4): `Test/test_turbulence_options.py` (8 pruebas). Placa plana con SST a Re = 10⁶ (`Test/manual/sst_flat_plate.py`, mismos 6150 grados de libertad): con Q4 (40×24) cierra el residuo a 1e-11 en 205 iteraciones, con C_f entre −16 % y −12 % de Schultz–Grunow (malla gruesa); con Q9 (20×12) no cierra en 500: el residuo se queda en 1e-2, solo en `ln ω` y `k`, en unos pocos nodos (x = 0.23 a 0.39, y = 4 a 7·10⁻³: el arranque de la capa límite turbulenta), y C_f pasa de −16 % a +8 %. La hipótesis de los puntos de quiebre (`max`/`min` del modelo) queda descartada: con máximos y mínimos suavizados (anchura relativa 0.01 y 0.05) no cierra y el residuo de `ln ω` empeora (0.15 a 0.24), y con 0.05 el C_f sube a +25 %. Queda sin resolver, como investigación aparte.

Bloque 6 del plan de limitaciones (2026-11-29): entrada con valores explícitos de `b` (`addBC_InflowEdges(values=...)`): un fundido que entra en reposo desarrolla su tensión como el arranque de cortadura simple (τ_xy y N₁ a segundo orden, 7.4 %, 1.9 % y 0.43 % en τ_xy); informe del efecto de la difusión (`ve.diffusionEffect`, igual que dos modelos por separado); aviso de Giesekus fuera de 0 ≤ α ≤ 1/2 y de PTT con ε < 0: `Test/test_viscoelastic_limits.py` (4 pruebas). La validación frente a Alves 2003 y el hinchamiento viscoelástico con superficie libre ya estaban hechos.

Bloque 7 del plan de limitaciones (2026-11-29): la "fuga" de memoria de `FreeSurface3D` eran ciclos de referencias sistema ↔ términos que retenían matrices grandes hasta que llegaba el recolector (+210 MB por iteración con 15 mil incógnitas, +1.5 GB con 90 mil); `Model._discard_system` los libera al instante y la memoria queda plana (603 MB en 10 iteraciones). Reintento de las superficies libres con relajación a la mitad (hinchamiento igual al de la corrida sin fallos a 2e-5). Calidad de forma de los elementos (`Source/Pre_processing/Quality.py`: jacobiano escalado y razón de aspecto en 2D y 3D) y ensamblado del pseudo-sólido por bloques (pico de 204 a 59 MB): `Test/test_mesh_quality.py` (6 pruebas) y `Test/test_free_surface_limits.py` (3 pruebas). Remallado 3D hecho después (ver abajo).

Bloque 8 del plan de limitaciones (2026-11-30): el "ruido de 2 % de ciclo a ciclo" de la presión máxima no era de los lotes del frente (idéntica con `batch` 0, 0.1 y 0.5): la capa congelada se cortaba por celdas enteras y la presión subía y bajaba en escalones de 1.2 %; `setThermal(smooth_freeze=True)` la cuenta por fracción de celda: rugosidad de 4.6 % a 0.001 % al barrer el molde, y el error de la fluidez frente a una losa con solución exacta de 37 % a 5.5 % con 12 celdas (1.3 % con 24, 0.35 % con 48). `cp(T)` y `k(T)` del fundido (frente al método de líneas: 0.25 K sobre 190 K; energía de la cavidad a 4e-4) y la orientación de fibra en `jax` (igual a `numpy` a 2e-16, 5 a 10 veces más rápida): `Test/test_hele_shaw_limits.py` (5 pruebas). Pendiente: aire comprimible, `cp` con la cristalinidad, cristalización inducida por el flujo, empaque por etapas.

Bloque 9 del plan de limitaciones (2026-11-30), llenado multifase: el error de la pared (primer orden) se midió y no se corrigió: el flujo ve +3.2 % de fundido de más con 12 elementos de alto y +1.7 % con 24 (cociente 1.91), la masa del conjunto de nivel sigue lo que entra a 4e-4 y el frente va a 1.074 U y 1.044 U; `MoldFilling.wall_excess()` y `volume_seen` en el historial lo informan. Un cuarto intento (transportar el frente con la velocidad tangencial de la primera capa interior) empeora (+5.5 % de pendiente, 6.0 % de exceso con 10 elementos). Con 8 a 10 elementos la curva presión–frente no es lineal (pendiente por tramos de −41 % a +27 %; el +2.2 % citado antes, +3.2 % medido ahora, era un ajuste global afortunado): hacen falta 12 o más. `Test/test_mold_filling_limits.py` (2 pruebas). La carcasa de Cadmould no se compara con el multifase (millones de elementos 3D).

Lo que sigue pendiente:
- `Mesh.setElementShapeFunction` solo registra el tipo de función de forma (se mantiene por compatibilidad con los ejemplos).

### Acoplamiento calor-masa
- Operativo con `Model(psc=[ht, mt])`: Arrhenius con la T del campo, calor de reacción `dH`, y coeficientes de difusión que
  dependen de otros campos (`k(T)`, `k(c)`, `D(T)`, `D(c)` con `depends_on`). La velocidad se comparte con `model.physics.setVelocity(v)` y se estabiliza con `setStabilization('SUPG')`.
  No incluye todavía `rho Cp(T)`, velocidad calculada por un solver de fluidos, ni captura de choques.
- Las leyes de difusión deben escribirse con `jax.numpy`; si se cambia la función hay que reasignarla (se compila por función).
- **Varios estados estacionarios (ignición):** con exotermia fuerte puede haber más de una solución. Newton puede caer en
  otra rama o tardar muchas iteraciones cerca de la ignición (con `Q = 300` y `k0 = 3e4` el caso de prueba necesita
  unas 160 iteraciones). Recomendación: marchar en el tiempo hasta el estacionario y usar ese estado como inicial.
- **Escalado en Newton:** el residuo se escala fila a fila con la diagonal del jacobiano inicial (cada ecuación en las
  unidades de su incógnita) y con el tamaño de su campo (`System.field_scales`, Etapa 17). La tolerancia relativa pasó de
  1e-8 a 1e-10 para conservar la exactitud de los casos 1D.
- `heat.Convection = True` etc. deben asignarse en la parte (`model.physics.heat`), no en la combinación.

### Fluidos (Etapa 9)
- Solo Darcy está operativo como física de flujo; la velocidad pasa a otra física en los puntos de Gauss (acoplamiento
  en un sentido, misma malla). El acoplamiento monolítico con un campo de velocidad calculado llega con Navier–Stokes.
- `GradientLawTerm` evalúa un arreglo `W` de tamaño `nel·ngp·nne·nc·nc(1+dim)` por campo; es genérico pero más lento que
  un operador dedicado. Para Navier–Stokes en mallas grandes conviene un operador de convección vectorizado propio.
- `derived_fields` solo se añade en estudios estacionarios.
- La ley de potencia con `n < 1` necesita regularización (`(γ̇² + ε²)^((n-1)/2)`) y un punto inicial no nulo.

### Fluidos (Etapa 10, Stokes)
- **Presión de igual orden:** la teoría de P1/Q1 estabilizados da presión O(h) en norma máxima y O(h^1.5) en L2, y es
  lo que se mide. El esfuerzo recuperado vuelve exacta la caída de presión en canales (Q4) pero no mejora el orden
  general. Para presión de orden 2 está Taylor–Hood: `generate2DMesh(..., order=2)` o `gmsh.model.mesh.setOrder(2)`.
- **Contorno totalmente Dirichlet:** el caudal discreto de la velocidad interpolada `∮u_h·n` no es cero exactamente;
  la incompatibilidad cae en el nodo donde se fija la presión (pico local que no converge) y contamina la velocidad.
  Con al menos una salida o tracción no ocurre. Si todo el contorno tiene velocidad, use datos con caudal nulo exacto
  (paredes, tapa deslizante).
- **Esfuerzo recuperado cerca de paredes:** con fuerzas viscosas normales grandes en la pared equilibradas por una
  fuerza de cuerpo (casos manufacturados artificiales) la presión en la pared empeora respecto a PSPG simple.
  Se puede desactivar con `physics.viscous_projection = False`.
- Simetría y deslizamiento en paredes de cualquier dirección (las alineadas fijan una componente; las demás atan las componentes del nodo, `System.tie_dofs`). Salida desarrollada oblicua solo en 2D.
- `rho` debe ser un número (masa y `tau`); `mu` puede ser número, función de las coordenadas o `Model.region_field`.

### Fluidos (Etapa 11, Navier–Stokes)
- A Re alto Newton con búsqueda de línea se estanca (cavidad Re = 5000 desde el reposo: más de 2 minutos sin converger).
  Usar `globalization='pseudo-transient'` (24 iteraciones, sin continuación; a Re = 10000 converge en 48, sin validar). Picard es más robusto lejos de la solución
  pero converge linealmente.
- El tangente omite `dτ/du`: la convergencia no es estrictamente cuadrática, pero 5–7 iteraciones bastan en los casos
  probados.
- Sin estabilización de captura de discontinuidades (no hace falta en flujo incompresible laminar).

### Fluidos (Etapa 12, no newtonianos y acoplamiento térmico)
- Las leyes con fluencia (Bingham, Herschel–Bulkley) son regularizadas: el tapón es casi rígido, no rígido. Valores de
  `m·τ_y/μ_p` muy altos endurecen Newton (cientos de iteraciones). `globalization='pseudo-transient'` es unas 10 veces más
  rápido en `m` = 2000 (128 iteraciones frente a 172, sin búsquedas de línea), pero con `m` = 2e5 necesita 396 iteraciones
  frente a 176 y queda menos exacto (1.7e-5 frente a 2.1e-6).
- Las leyes de adelgazamiento convergen mejor partiendo de una solución newtoniana (resolver con `setViscosity` y luego
  activar la ley); los ejemplos lo hacen así.
- El residuo SUPG del calor incluye convección y la fuente constante, no la disipación viscosa ni reacciones: pequeña
  inconsistencia O(τ Φ).
- Cross–WLF con presión (`D3`): lee `p` como campo, con su nivel absoluto, y es exigente para Newton si `D3 p` es grande.
- Con una ley de viscosidad, cada iteración multiplica `Q @ dσ/dx` (dispersa); es más caro que el caso newtoniano.
  `viscous_projection = False` lo evita a costa de la consistencia de la PSPG.

### Fluidos (Etapa 13, axisimétrico)
- Coordenadas fijas: `x = r`, `y = z`, eje en `x = 0` (radios negativos se rechazan). Sin giro (`u_θ = 0`).
- Con igual orden, la presión de los nodos del eje converge con orden 1 (las funciones de prueba del eje llevan el peso
  `r → 0`). Con Taylor–Hood, Hagen–Poiseuille es exacto también en el eje.
- `GradientLawTerm` no añade términos de aro a los campos vectoriales: los escalares son correctos, y una ley puede recibir r
  con `gauss_inputs`.
- Fluidos inelásticos: la pérdida de entrada de una contracción (corrección de Bagley) es pequeña; en polímeros reales
  domina la elasticidad del fundido (viscoelástico, Prioridad 6 de la Etapa 17).

### Fluidos (Etapa 14, transitorio)
- **Esquema recomendado para flujo: BDF2** (L-estable, y el único con paso adaptativo). Crank–Nicolson es de orden 2 y más
  preciso a igual paso, pero no amortigua los modos rígidos. El término de orden 1 que quedaba en su presión no era de la
  PSPG: la presión implícita del paso pertenece a t_n + θ dt. La historia ya la da en t_{n+1}; el primer paso no se corrige.
  Euler implícito: orden 1.
- La presión del arranque desde el reposo tiene un pequeño error espacial de la PSPG (curvatura grande cerca de las
  paredes) que decae con el tiempo.
- Paso adaptativo solo con BDF2 (`adaptiveTol`). No prevé lo que aún no ha ocurrido: **un paso largo puede saltarse un pulso
  que no ha empezado**, así que con pulsos hay que fijar `adaptiveMaxStep`. El primer paso es `timeStep`: debe ser pequeño.
- Condiciones en el tiempo (`setBCTime(campo, aristas, f)`): multiplican valores fijos, tracciones, presiones y flujos dados
  por f(t). No alcanzan a los flujos no lineales, y los estudios estacionarios las ignoran (f = 1).
- Coste: con Newton modificado la tangente se reconstruye pocas veces (×1.8 a ×3.5 en transitorio; cilindro con 2926 nodos
  y 800 pasos: 6.7 min). Cada paso hace más iteraciones (10 de media frente a 4), pero mucho más baratas. No acelera los
  estudios estacionarios.

### Fluidos (Etapa 15, convección natural y especies)
- Boussinesq con β constante; sin dependencia de la densidad en la inercia. La presión es la desviación de la
  hidrostática (`ρ₀ g` no se incluye).
- Triángulos: una fuerza de cuerpo que es un gradiente (estratificación) se equilibra solo de forma aproximada y
  aparecen corrientes espurias pequeñas que convergen con orden 3; Q4 estructurado lo equilibra exactamente.
  Taylor–Hood no lo resuelve: las corrientes bajan de orden pero no desaparecen. Lo evitaría una discretización robusta en
  presión (H(div), o Taylor–Hood con proyección).
- A Ra alto conviene la continuación en Ra (como en los ejemplos).

### Fluidos (Etapa 16a, turbulencia)
- Spalart–Allmaras sin el término de transición `f_t2` y sin funciones de pared: el primer nodo debe quedar en y⁺ ≲ 1.
- La distancia a la pared es la geométrica mínima a los segmentos, no una ecuación. Cuesta nodos × segmentos, y no tiene en
  cuenta la visibilidad (atraviesa obstáculos, como en casi todos los códigos RANS).
- Newton directo converge en el canal, incluso desde un estado uniforme (escalado por campo). Falta probar SA en flujos con
  separación; para ellos está `globalization='pseudo-transient'`.
- k-ω SST (`sst`): incógnitas k y `ln_omega` (ω queda en `model.sol['omega']`). **Validado solo en el canal**, y solo con
  `globalization='pseudo-transient'`: Newton puro diverge. U_c⁺ queda 2.5–4.3 % bajo la DNS en cualquier malla, también
  en el resolvedor 1D independiente: es del modelo, no de la discretización.
- **k-ω SST en placa plana:** en Q4 40×48 a Re_L = 1e6 **el residuo ya cierra** (291 iteraciones, 277 s), con C_f de −11.3 a
  −6.0 % frente a Schultz–Grunow. Lo cerró un suelo de k de 1e-3 del valor de entrada (`addBC_TurbulenceEdges`), más retener los
  nodos en el suelo (`System.hold_clipped`) y refrescar la escala del residuo en cada iteración. **En Q9 no cierra:** 20×24 acaba
  con C_f de −10 a +22 % sin converger, y 40×32 sigue en 500 iteraciones lejos de la solución (C_f uniforme, sin sentido físico).
  Con k y ln ω lineales en Q9 (probado y descartado) tampoco cierra, y el C_f empeora al refinar (de −12/+2 % a −5/+20 %). Prueba: `Test/test_quadratic_gaps.py`, en Q4;
  `Test/manual/sst_flat_plate.py` para repetir el caso en Q9.
- k-ω SST en transitorio desde un estado aproximado puede divergir (canal Re_τ = 395, BDF2, dt = 0.02, con Newton completo y
  modificado por igual): la simulación se detiene con aviso. Conviene partir de la solución estacionaria.
- k-ω SST: arrancar con k muy pequeño puede tardar (canal desde estado uniforme: 126 iteraciones frente a 9) y el flujo
  laminar es solución del modelo.
- **Escalón de Driver–Seegmiller (`Test/manual/backward_step.py`, Q4, 12 150 elementos, y⁺ ≈ 1, Re_H = 36 426, Re_θ = 5139, techo viscoso):** SST converge en
  530 iteraciones con x_r/H = 6.40, frente a 6.26 ± 0.10 del experimento y cerca de 6.50 de SST en NASA TMR (`tmbwg.github.io/turbmodels/backstep_val_sst.html`). SA
  converge en 234 con 5.95. δ99 = 1.34 H (1.5 en el experimento). No se compararon C_f, C_p ni perfiles. **En Q9 SST no cierra** (500 iteraciones, 3020 elementos, a Re_θ = 3019). Sin prueba automática: 33 min.
- **En mallas cuadráticas, SST solo está validado en el canal:** para capas en desarrollo o separación usar Q4 (T3 no se ha probado en placa ni escalón).

### Codo mezclador (`Test/manual/mixing_elbow.py`: T6 curvos con capa límite, SA y calor, agua)

- En 28 963 nodos converge en 194 iteraciones (30 min). Masa exacta (6e-16); T media de salida 28.48 °C frente a 28.53 °C del balance (la cifra anterior, 28.44, venía de integrar con trapecios un perfil cuadrático). **En esa malla la temperatura local no es fiable:** va de 13.8 a
  44.1 °C con entradas a 20 y 40 °C. **No se debe a y⁺:** con el esfuerzo real en la pared, y⁺ del primer nodo tiene mediana 1.16 y máximo 4.8 (primer vértice: 3.05 y 9.6), y solo 0.9 % de los nodos se pasa
  más de 0.5 °C, más a menudo lejos de la pared (1.8 % a d > 20 mm, 0.4–0.6 % a d < 2 mm). Se concentra en la unión de la entrada lateral: 13.8 °C en la esquina (324, 43) mm y hasta 44.1 °C dentro del chorro caliente, a 7–17 mm de la pared.
  **La causa es la resolución del frente de T**, medido con `Test/manual/elbow_heat_only.py`: con propiedades constantes T no realimenta al flujo, así que se resuelve solo el calor sobre el flujo guardado, en segundos (reproduce la T acoplada a 2.4e-8 °C). Cada T6 se parte en 4 conservando u y ν_t:

  | Nodos | T (°C) | Área con exceso > 0.5 °C | Exceso a más de 5 mm de las esquinas | T media de salida |
  |---|---|---|---|---|
  | 28 887 | 13.75 a 44.10 | 481.7 mm² (0.73 %) | 4.10 °C | 28.481 |
  | 114 717 | 16.38 a 43.43 | 121.4 mm² (0.19 %) | 1.80 °C | 28.428 |
  | 457 209 | 17.03 a 44.47 | 4.8 mm² (0.01 %) | 0.72 °C | 28.424 |

  Queda un pico que no baja en la esquina (325, 44) mm, donde se encuentran las corrientes de 20 y 40 °C: un salto de T en un punto, con área cada vez menor. **No es el SUPG con k de una ley:** en la malla base, k en τ da 12.96 a 44.13 °C, y k también en el residuo, 13.08 a 44.17 °C, con la misma área (0.73–0.74 %). Sin SUPG empeora: −1.89 a 47.15 °C y 2.04 %.
  Salvedades: solo se refina T, no el flujo. El refinamiento acoplado no dio respuesta: la caja a 2 mm (31 051 nodos) deja igual el núcleo del chorro, que ya tenía h ≈ 1.9 mm, y da 13.82 a 44.10 °C; las de 1 y 0.5 mm (37 453 y 55 402 nodos), y el calor sin SUPG en acoplado, no convergieron en 90 min corriendo a la vez (residuo relativo 4–5 % las dos primeras, 7e-3 y CFL bajo el último).
- **El balance de energía no cierra por la divergencia discreta del flujo:** la diferencia con 28.527 °C es ∫T div(u) / Q (−0.046, −0.097 y −0.101 °C en los tres niveles, hasta 0.002 °C de lo medido). El término convectivo no es conservativo y Taylor–Hood no da div(u) = 0 punto a punto (norma L1 de div(u) / Q ≈ 0.46). Por eso, al refinar T, la diferencia crece a 0.10 °C y no se cierra; refinar solo T no la corrige.
  - **Forma conservativa (descartada):** añadir c T div(u) al término, div(c u T), cierra la identidad, pero en el codo, con el flujo congelado, T va de −42 631 a 4 728 °C: c div(u) actúa como una reacción de signo arbitrario. No se incorporó.
  - **Grad-div (`ff.setGradDiv(γ)`, opción nueva, desactivada por defecto):** con γ = 40 Pa s (ρUL de la entrada principal) la norma L1 de div(u)/Q baja de 0.454 a 0.068, la T media de salida pasa a 28.521 °C (−0.006 frente al balance, igual a ∫T div(u)) y converge antes (163 iteraciones, 1211 s, frente a 206 y 1593). T va de 18.35 a 44.48 °C (0.53 % del área se pasa más de 0.5 °C).
    **Tiene un costo en precisión:** en Kovasznay (Re = 40, ρUL = 1), con γ = 1 el error de u se multiplica por unos 3 en Q9 y T6, y el de p por 6 a 9 en T6; con γ = 10, el de u por 11–12 y el de p hasta por 80. Cambia el flujo del codo (ν_t/ν máx. 596 frente a 504) sin referencia que diga cuál es mejor. En la unión en T de la prueba baja la norma L2 de div(u) solo un 18 %, porque la dejan las esquinas de las entradas.
    Recomendación: usarlo cuando importe el balance de un escalar convectado (temperatura de mezcla), con γ del orden de ρUL o menor, y comparar con γ = 0.
- En 14 450 nodos no cierra: sin SUPG en el flujo se estanca en 2e-3 relativo (agotó los 57 min), y con SUPG se detiene a las 33 iteraciones (T de 18.1 a 48.8 °C). Sin referencia de campos: solo los balances.
- La física de calor no tiene difusividad turbulenta propia. El caso la añade con `setConductivityLaw(k + ρ Cp ν_t / Pr_t, depends_on=('nut',))`, y no se ha validado por separado.
- **Arranque del pseudo-transitorio desde u = 0 con una entrada impuesta (resuelto):** se viola la continuidad, la presión del paso crece como 1/CFL y bajar el CFL agranda el residuo; antes se detenía tras 10 pasos rechazados.
  Ahora, si la marcha no acepta ningún paso, vuelve a empezar desde un paso de Newton del flujo solo (u y p, los demás campos fijos), que en u = 0 es Stokes con la viscosidad del estado. Unión en T de `Test/test_quadratic_gaps.py`:
  Q9 y T6 convergen en 25–26 iteraciones (10 de ellas los pasos rechazados). Solo se usa como respaldo: el igual orden con PSPG arranca bien desde cero, y desde el Stokes un caso Q4 con SA tardaba más (235 iteraciones frente a 36).
- La malla original del cuaderno (`lc = 0.6` mm) daría cientos de miles de elementos, y aun así sin capa límite; sin funciones de pared hace falta y⁺ ≈ 1.
- **Codo con k-ω SST (`example_mixing_elbow.ipynb`, función `mixing_elbow_mesh`, 2026-12-05):** T3 con capa límite, 7 991 nodos, entradas con perfil 1/7, sin calor.
  Con `cflMax=30` y `nonlinearTol=1e-5` converge en 608–650 iteraciones (dos ejecuciones, unos 20 min). **Sin límite de CFL no converge:** tras 800 iteraciones
  el residuo relativo queda en 4.8e-3 con CFL ≈ 1e3 (mínimo alcanzado 5e-5). Desbalance de masa 5e-17; y⁺ estimado del primer nodo (u_τ = √(ν|u|/d)):
  mediana 0.82, percentil 95 2.3, máximo 70 (no se localizó); ν_t/ν máximo 453. **El caudal que entra es menor que el nominal:** −3.2 % en la entrada
  principal y −8.0 % en la lateral, por interpolar linealmente el perfil 1/7 con aristas de 5 y 2.8 mm. Sin referencia de campos: SST en T3 sigue sin validar.

### Fluidos (Etapa 17, viscoelástico)
- `Model(psc=[ff, ve])`, solo con Taylor–Hood, estudios estacionarios y BDF2 (Crank–Nicolson se rechaza). Isotermo o con `ht`; el hinchamiento
  real se calcula con `FreeSurface` (la contracción del ejemplo solo estima el de Tanner).
- **Límites medidos:** canal hasta Wi de pared 128 con 16 elementos (error comprobado, 1e-3); Couette correcto hasta Wi ≈ 32–95, según
  el factor de continuación; cilindro hasta Wi = 1 validado, sin medir más allá; contracción 4:1 (Oldroyd-B, β = 1/9) hasta Wi = 3.5 con h/4, 4.475 con h/8 y **2.425 con h/16** (continuación adaptativa hasta 1/8 del paso): el
  límite baja al refinar, como en la literatura con SUPG (Kaufmann et al., arXiv:2112.06829: 8.27, 2.37 y 1.64 en mallas comparables). Donde converge,
  X_R y u máx. convergen hacia Alves et al. 2003 (tabla arriba). C, sin referencia: 0.367, −0.035, −0.502, −0.988, −1.481 a Wi = 0, 0.5, 1, 1.5, 2 (h/16), a
  2.5 % de h/8 en Wi = 2. El ejemplo medía X_R en los puntos de Gauss y por H: la medida salía cuantizada (1.417 h en tres Wi); ahora es nodal y por h. **Reómetro con 4 modos Giesekus:** sin ayuda, hasta
  γ̇ₐ ≈ 40 s⁻¹, limitado por el modo largo (λ = 1 s) con `det b → 0` en la pared junto a la esquina; con difusión artificial localizada,
  hasta **618 s⁻¹** con 159 413 incógnitas (falla a 990) y 260 s⁻¹ con 47 518: refinar llega más lejos.
- **Difusión artificial (`setDiffusion`):** cambia la solución, y justo la pérdida de entrada. A 9 s⁻¹, frente a 0.075 bar sin ella: global
  c = 1, +16 % (y −5 % en τ_w: no usarla así); radio 0.3 R_c, c = 1, −7 % con s = 4 y −4 % con s = 2; radio mayor o c mayor, peor (−20 a −35 %).
  τ_w y la caída total apenas cambian (≤ 0.1 %) si es local. En el cilindro global con c = 0.1 da −3.3 % a Wi = 1 en malla gruesa.
- **Resultado de Bagley, espectro ilustrativo:** frente al fluido inelástico de igual viscosidad (`inelasticEquivalent`, τ_w coincide a 4 cifras), la
  razón de pérdidas de entrada con Giesekus (α = 0.3) es 0.84, 0.96, 1.11, 1.33 y 1.48 a 9, 59, 151, 386 y 618 s⁻¹. Incertidumbre del orden del 4 %, y
  sesgada a la baja por la difusión. **Con PTT lineal (ε = 0.25) e iguales μ y λ es muy distinta:** 0.70, 0.73, 0.78, 0.89, 0.96, 1.06 y 1.18 a 9, 59, 151, 386,
  618, 990 y 1583 s⁻¹ (malla gruesa, s = 4). El aumento de Bagley depende del modelo, no solo de la curva de viscosidad: hace falta ajustar datos
  extensionales. **Sin validar frente a experimentos**, ni con un espectro medido.
- **PTT llega más lejos que Giesekus:** en el reómetro con s = 4, 94 s⁻¹ sin difusión (Giesekus ~40) y al menos 1583 s⁻¹ con difusión local (Giesekus 241).
- **Ajuste de parámetros (`Source/Physics/Fitting.py`):** sobre errores relativos (logaritmos). Validado solo con datos sintéticos: sin datos
  de un material real todavía. Lo que mide cada ajuste y sus límites:
  - **Cross–WLF:** A2 fijo en 51.6 K por defecto. D1, D2 y A1 uno a uno quedan mal determinados con cuatro temperaturas en 60 K (D1 cambia
    órdenes de magnitud entre muestras de ruido), pero μ0(T) en las temperaturas medidas queda a ≤ 4 %: no extrapolar en temperatura. Un
    Cross de un solo n deja un 13 % sobre un espectro que acaba en 1e-3 s, porque la viscosidad cae cada vez más rápido: 3.6 % con modos
    hasta 1e-5 s, como un fundido.
  - **Espectro:** 2 tiempos por década, una década más a cada lado de la ventana; sin ella, los modos cortos se acumulan en el primero
    (12 % frente a 2.4 %). `refine=True` baja el rms, pero puede mover η0 (+9 % en ese caso). Fuera de la ventana de frecuencias es extrapolación.
  - **WLF:** C1 y C2 uno a uno se mueven ~8 % con el ruido de cuatro a_T; el desplazamiento que dan, a ±0.013 en log10 a_T.
  - **α y ε:** solo desde la viscosidad de corte, dentro de la ventana del espectro. Sin datos extensionales, que fijarían mejor el
    parámetro del que dependen las pérdidas de Bagley.
- **Llenado Hele-Shaw (`Source/Physics/HeleShaw.py`), etapa 1, isotermo:** presión div(S ∇p) = 0 con la fluidez S = ∫ z²/η dz del espesor (tabulada
  por espesor, en capas de Gauss–Legendre, para cualquier ley de viscosidad), Newton con la tangente completa (Picard no converge con n = 0.35)
  arrancado por Picard amortiguado; frente por volúmenes de control con factor de llenado (FAN, Wang y Hieber): masa exacta, frente a un volumen de
  control. Elementos lineales (T3, Q4). Límites y lo aprendido:
  - Un conjunto de nivel transportado por la velocidad de una mezcla fundido–aire se probó primero y se descartó: el caudal de los elementos que corta
    el frente y del aire junto a él no es fiable con un salto de fluidez de 1e4 (el frente de un disco salía 1.5 % lento o 4.6 % rápido según cómo se
    reconstruyera la velocidad). Antes de eso, en la tira, hizo falta fluidez constante por elemento y evaluar el fundido a su propio gradiente.
  - Se avanza un nodo por paso: 5835 pasos y 11 min en un cuarto de disco con 0.5 mm. Llenar varios nodos por paso queda pendiente.
  - Sin empaque todavía (etapa 3: Tait) ni entradas por presión.
- **Llenado Hele-Shaw, etapa 2, no isotermo (`HeleShawFilling.setThermal`):** cada nodo lleva un perfil T(z) en celdas de volúmenes finitos a lo
  largo del medio espesor (simetría en el plano medio, pared con coeficiente de contacto o a T de molde). Por paso: convección en el plano, implícita,
  aguas arriba por celda, con el caudal de los flujos del elemento finito K_ij (p_i − p_j) repartido entre las celdas según el perfil de velocidad de
  cada elemento; luego conducción en z con el calentamiento viscoso, implícita (tridiagonal por nodo). La fluidez integra z²/η(γ̇, T) celda a celda
  (dos puntos de Gauss por celda, γ̇ por Newton en un núcleo de jax); las celdas por debajo de `T_noflow` se congelan. Lo aprendido:
  - La forma no conservativa de la convección (solo el caudal que entra) perdía el 9 % del calor generado con paredes adiabáticas: en el frente
    las celdas de pared reciben poco caudal pero ocupan su parte del volumen. La forma conservativa con intercambio vertical (el exceso de una celda
    pasa a las que reciben menos, con la temperatura de mezcla de su nodo) es el flujo fuente en el frente y conserva la energía exactamente.
  - El calor de cada elemento va al fundido que contiene (Σ w_ei f_i), no al volumen completo de sus nodos: si no, el frente ganaba un 2.4 % de
    más (orden 1 en la malla).
  - Elementos congelados en todo el espesor salen del sistema, igual que bolsas de fundido aisladas del frente; el llenado se detiene con
    `short_shot` cuando ningún nodo recibe fundido. La capa congelada es más gruesa entre la entrada y el frente, y es ahí donde cierra el paso.
  - Ejemplo (`Example_Filling_NonIsothermal.py`, POLYFORT con Cross–WLF ajustado, placa 100 × 60 × 2 mm, molde a 50 °C, coeficiente 5000 W/m²K, `T_noflow` = b5 del Tait, 180.7 °C): presión de entrada al final con llenados de 0.25, 0.5, 1, 2 y 4 s: 14.25, 13.75, 14.19, 17.45 y 22.77 MPa (capa congelada media 12, 18, 27, 40 y 65 %), frente a 11.13, 9.20, 7.56, 6.15 y 4.94 MPa isotermo: la curva U con el mínimo cerca de 0.5 s. Ningún dato medido de presión para compararlo; el valor de `T_noflow` y del coeficiente de contacto pesan mucho y son supuestos.
  - Coste: unas 6 veces el isotermo (un núcleo de jax por iteración de Newton y un sistema de n × celdas por paso).
  - Pendiente: cp y k con T, la cristalización, el molde con su propia conducción, entradas por presión en el llenado.
- **Empaque Hele-Shaw, etapa 3 (`HeleShawFilling.setDensity`, `pack`, `shrinkage`):** tras el llenado (incompresible) cada nodo guarda su masa
  m_i = V_i ρ̄_i, con ρ̄ la media de ρ(p, T) de Tait en las celdas del espesor. Por paso, implícito: V_i ρ̄_i(p) − m_i + dt (K_ρ p)_i = 0, con K_ρ
  la rigidez de ρ_e S_e (flujos de masa); la entrada a la presión de empaque (su reacción es la masa que entra) y luego cerrada. La masa se conserva
  exactamente; la temperatura sigue con los mismos flujos de masa (el paso de temperatura se generalizó a contenidos en volumen o en masa). La
  presión no baja de la ambiente (la pieza se despega: el nodo conserva su masa). Cada nodo guarda su volumen específico al congelarse en todo el
  espesor; contracción volumétrica 1 − v(ambiente, T_amb) / v_congelado. Lo aprendido:
  - Un punto fijo sobre S no converge al empezar el empaque (gradiente del final del llenado, n = 0.26): hace falta Newton con la tangente de la
    fluidez, como en el llenado.
  - Al bajar de la transición el Newton proponía presiones absolutas negativas (el Tait da NaN): se acota y el nodo pasa al conjunto activo.
  - Compresibilidad: cada nodo tiene su ecuación, así que nodos congelados y bolsas aisladas ya no dejan el sistema singular.
  - Ejemplo (`Example_Packing_HeleShaw.py`): la primera versión, con llenado incompresible, daba 12.349 g con 4 s de empaque y 11.756 g sin él; los números actuales, con llenado compresible y cambio V/P, en el apartado siguiente. `T_noflow` (180.7 °C, el b5 del Tait) y el coeficiente de contacto (5000 W/m²K) son supuestos que pesan mucho; sin medidas de la pieza para comparar.
  - Pendiente: perfil de empaque por etapas (ya admite f(t)), alabeo (necesita la contracción por capa y la mecánica), cristalización y
    orientación de fibra.
- **Llenado compresible y calentamiento por compresión:** con `setDensity`, `fill()` usa el mismo paso compresible que el empaque, con la entrada
  como caudal de masa Q ρ(p, T_fundido); un nodo está lleno cuando sale del conjunto a presión ambiente o alcanza su masa V ρ(ambiente, T). Cada
  paso dura hasta el llenado del siguiente nodo con las tasas del paso anterior (como mucho 4 veces el último) y se repite más corto si con sus
  propias tasas un nodo se llena antes o si se llena un nodo que no recibía. `fill(switchover=0.98)` es el cambio V/P; `pack()` llena el resto.
  En la energía, β T Dp/Dt (dp/dt del nodo y la diferencia de presión del fundido que llega). Lo aprendido:
  - El estado lleno de un nodo es permanente: al enfriarse, ρ(ambiente, T) sube y un nodo lleno quedaría "por llenar" detrás del frente. Los
    nodos llenos que el enfriamiento deja cortos de masa quedan a presión ambiente y reciben fundido; el frente espera por ellos.
  - El nodo se da por lleno al 99.9 % de su masa: con 1e-6 el siguiente paso era casi nulo y crecía 2× por paso (10 pasos por nodo).
  - A caudal constante, una cavidad compresible casi llena solo recibe lo que se comprime: el último nodo llevaba la presión a 450 MPa. De ahí
    el cambio V/P.
  - β de `TaitPVT.expansion` sin el salto de la transición ni el término vt del sólido (volumen de cristalización): con ellos la expansión
    enfriaba 31 K en una cavidad sellada, cuando sin ellos son unos 9 K; el calor latente que representan no está modelado.
  - La densidad de cada paso compresible usa la temperatura predicha para su final (la tasa del paso anterior): con la del inicio, el déficit del enfriamiento de un paso quedaba para el siguiente, de un solo volumen de control, los nodos llenos cerca del frente quedaban a presión ambiente y el empaque no pasaba de x ≈ 72 mm en la placa. El error del estado de Tait frente a la temperatura alcanzada baja con el paso (8.7e-4 y 2.7e-4 con 0.1 y 0.05 s, el mayor en la transición). Ejemplo (`Example_Packing_HeleShaw.py`, llenado compresible en 1 s hasta el cambio V/P al 98 %, 12.90 MPa y 11.524 g; luego 80 % de esa presión): 4 s de empaque dan 12.356 g y contracción de 4.2 a 8.3 % (media 5.9 %); 0.5 s dan 12.001 g y de 7.3 a 10.4 % (media 8.6 %), mayor junto a la entrada, que queda caliente y sin empaque. El sensor a 90 mm sube a 5.5 MPa. Unos 7 min.
- **Cristalización (`Source/Physics/Crystallization.py`, `HeleShawFilling.setCrystallization`):** cinética de Nakamura con la tasa de
  Hoffman–Lauritzen sobre el semitiempo (Chan e Isayev 1994). Cada celda del espesor lleva el tiempo de Nakamura τ = ∫K(T) dt, transportado
  con el fundido como la temperatura (el fundido nuevo entra con τ = 0), y X = 1 − exp(−τⁿ): sin la singularidad de la forma diferencial en
  X = 0 ni semilla. Calor latente ρ L dX/dt en la conducción a lo largo del espesor (punto fijo con la tasa a la temperatura media del paso);
  celdas con X ≥ `X_noflow` no fluyen; con `pvt=TaitPVT` la densidad sigue a X, (1 − X) v_fundido + X v_sólido (la rama sólida sin vt, que
  era la cristalización de la medida lenta), y la contracción usa la cristalinidad alcanzada. Lo aprendido:
  - El factor de la tasa es (ln 2)^(1/n), el que da X(t½) = 0.5: la primera versión usaba ln(2)/n, y la prueba de X(t½) no lo veía porque el
    semitiempo salía de la misma tasa; lo atrapó la comparación con la fórmula escrita.
  - La masa del empaque se toma del balance del paso en todos los nodos salvo la entrada fija: un conjunto activo que no se asentaba en 5
    pasadas dejaba un desajuste de 1e-8 kg; ahora 20 pasadas y la masa exacta aunque no se asiente.
  - Parámetros: no hay DSC de este material. La prueba y el ejemplo usan el ajuste Flash-DSC a 10 K/s de otro iPP, Sabic PP505P (Ferrer
    Fabón et al., PAMM 22, e202200193, 2022): ln(1/t½)₀ = 33.6, K_g = 0.58·10⁶ K², U* = 17200 J/mol, T∞ = 231.15 K, T_m,0 = 467.15 K,
    n = 3, L = 0.49 × 1.9·10⁵ J/kg. Su tabla final da K_g = 6.10·10⁻⁶, que no concuerda con sus propios ajustes (0.45 a 1.5·10⁶): se
    descartó. Con esos valores el semitiempo mínimo es 0.46 s hacia 100 °C; con los de DSC lenta, decenas de segundos.
  - Ejemplo (`Example_Crystallization_HeleShaw.py`, POLYFORT, la misma placa, empaque de 4 s al 80 %): con la transición del Tait, 12.356 g
    y contracción de 4.2 a 8.3 % (media 5.93 %); con cristalización (X_noflow 0.2, L del 70 % de polímero), 12.349 g, X final ≥ 0.98 en todas
    partes y contracción de 4.8 a 10.8 % (media 5.92 %): la entrada sigue fundida al terminar el empaque (a 140–180 °C el PP cristaliza muy
    despacio) y se contrae sin él, y a 90 mm el calor latente deja una meseta hacia 95 °C entre 6 y 8 s y alarga el empaque. Unos 19 min
    (la cristalización alarga el llenado de 7.5 a 11 min). Cinética de otro material: el ejemplo muestra el modelo, no esta pieza.
  - Pendiente: cristalización inducida por el flujo, cp con X, ajuste de la cinética a DSC (`Fitting`), orientación de fibra.
- **Compresibilidad (`Rheology.TaitPVT`, `Fitting.fit_tait`, `ff.setDensityLaw`):** continuidad conservativa (1/ρ_ref)[∂ρ/∂t + ∇·(ρu)], con la
  derivada temporal del paso (BDF2 o Euler; no Crank–Nicolson), −2/3 μ div u en el esfuerzo y, opcional, el calentamiento β T Dp/Dt. Sin ley de
  densidad todo sigue igual. La transición del Tait se suaviza en `width` K (1 K deja 0.036 % de error con medidas reales). Límites:
  - Solo Taylor–Hood y solo en el plano. La inercia y el ρCp del calor usan la densidad del material, no ρ(p, T).
  - La masa se balancea exactamente en espacio; en tiempo, ∂ρ/∂t = ρ_p ∂p/∂t + ρ_T ∂T/∂t es de primer orden en la linealización del paso.
  - La presión del modelo es manométrica: la ley lee p + `ambient`. Con densidad no hay referencia automática de presión (la fija la masa).
  - Corregido de paso, para todos los transitorios no lineales: el criterio de actualización despreciable compara con el tamaño que ha alcanzado
    cada campo, no solo con su valor actual (un fundido que queda en reposo tiene u ~ 0 y Newton no podía declarar el paso resuelto), y cuenta la
    presión compresible, que evoluciona sin matriz de masa (`System.evolving`).
  - `Cross` y `CrossWLF` aceptan `gamma_min`: en reposo la derivada de Cross no tiene cota. El empaque se resolvió sin depender de ello (lo que
    faltaba era d μ / d γ̇ en la tangente de −2/3 μ div u: sin eso Newton convergía linealmente, 9–30 iteraciones por paso frente a 2–4).
  - Empaque con las medidas del PP con fibra (`Example_Packing.py`: pvT y viscosidad Cross–WLF ajustadas, rms 0.036 % y 0.12 %): 50 MPa en rampa de
    5 ms a 230 °C, isotermo; la presión llega al extremo cerrado en ~6 ms y entra un 5.23 % más de masa, el aumento de densidad del Tait. 106 pasos
    adaptativos en 25 s. Un salto de presión en t = 0 obliga al paso adaptativo a bajar sin fin: hay que usar una rampa.
- **Superficie libre (`Source/Physics/FreeSurface.py`, `Model.moveNodes`):** estacionaria, por el método de la línea de corriente (Tanner): flujo con
  tracción nula en la superficie, dh/ds = u_t / u_s desde el borde del dado, nodos movidos en la dirección transversal en proporción, y repetir.
  Sirve con cualquier física del código, plano o axisimétrico, sin incógnitas nuevas. Converge en 10–13 iteraciones (factor ≈ 0.3 por iteración)
  también con Giesekus hasta Wi = 3. Límites:
  - El borde del dado es singular: B converge en malla con orden ≈ 0.8. La condición cinemática se cumple en los nodos; el caudal que cruza la
    superficie baja como h² (5e-6 Q con borde 0.00625 H), y |u·n|/|u| queda en ~3 % junto al borde.
  - Viscoelástico: entre mallas de borde 0.05, 0.025 y 0.0125 H la convergencia deja de ser monótona a Wi ≥ 0.75 (saltos 0.0005–0.0008 y
    luego 0.0013–0.0015): la capa de esfuerzos del borde no está resuelta; incertidumbre de 0.2–0.3 % en B.
  - Sin referencia tabulada para el viscoelástico: Crochet y Keunings (1982) está escaneado y el estudio con VOF (JNNFM 2018) no tiene tablas
    abiertas. Se comprueba el límite newtoniano, que el efecto a Wi bajo es lineal y la tendencia publicada (mínimo a Wi > 0, luego aumento).
  - Mover nodos solo en la dirección transversal sirve para hinchamientos moderados; sin remallado, tensión superficial ni gravedad. El
    no isotermo con superficie libre no se ha probado.
  - `motion='elastic'|'laplace'` (`Source/Simulation/MeshMotion.py`, `docs/fisicas/malla_movil.md`) propaga el desplazamiento de la superficie por un
    pseudo-sólido o un Laplace en lugar del mapa proporcional: mismo hinchamiento (0.5 %) y malla válida; plan en `docs/PLAN_MALLA_MOVIL.md`.
- **ALE transitorio del flujo (`Source/Simulation/ALE.py`, `Model.moveNodes(xy, dt)`, `Model.mesh_velocity`):** la convección usa `u − w` (compilada y numpy);
  `ale_march` avanza pasos de Euler implícito sobre una malla que se mueve. Invariancia de Galileo a 1e-15, flujo uniforme exacto con cualquier movimiento,
  Taylor–Green sobre una malla que se deforma con error que baja con `dt` (sin `w`: 3.4e-2 constante). También el calor (y masa y turbulencia, que comparten el término) y la conformación viscoelástica, con Galileo a 1e-15; sin BDF2 ni Crank–Nicolson.
- **Superficie libre transitoria con tensión superficial y gravedad (`Source/Physics/MovingFreeSurface.py`, `ff.addBC_FreeSurfaceEdges`):** fuerza de membrana en
  la forma débil (plano, axisimétrico, 3D sin test), cinemática explícita, interior por `MeshMotion`, tensión superficial semi-implícita (estable para cualquier `dt`).
  Presión de Laplace exacta (1e-5), oscilación de Rayleigh de cilindro y esfera a 0.3 %, onda estacionaria gravedad–capilar a 1.6 % (error del tiempo, primer orden).
  Línea de contacto con ángulo estático (`addBC_ContactLine`, fuerza de Young en el nodo de contacto, 2D y axisimétrico): casquetes de 60–120° en equilibrio
  y la extensión de un hemisferio hasta el casquete de 60° a 0.1 %. Sin ángulo dinámico ni histéresis, sin 3D; nodos solo por la normal.
- **Remallado 2D y transferencia de campos (`Source/Pre_processing/Remesh.py`, `march_remeshing`):** malla nueva desde el contorno actual por los grupos con nombre,
  interpolación de los campos, disparo por calidad (`scaled_jacobian`) o cada N pasos. Gota de Rayleigh con 4 remallados: 2.4430 frente a 2.4495 (0.27 %), área a 3e-5.
  Sin transferencia conservativa.
- **Remallado 3D (`remesh_3d` en `Source/Pre_processing/Remesh.py`, `Test/test_remesh_3d.py`):** desde las caras de contorno deformadas (superficies discretas de gmsh por grupo,
  reparametrizadas) se rellena el volumen con tetraedros (tet4/tet10) conservando los nombres de los grupos y la región; `locate`/`transfer` generalizados a 3D. Cubo con 374
  de 512 hexaedros invertidos: volumen y áreas de cara exactos (1e-9), campo lineal exacto, cuadrático exacto en tet10 y de orden 2 en tet4. En una pared curva el volumen
  pierde lo que pierden las facetas (cilindro: −4.9 %, −2.7 % con `scale=0.5`). `march_remeshing` lo usa en 3D (onda estacionaria en un tanque con un remallado hex27 → tet10: elevación a 3 % de la amplitud de la corrida sin remallar). Sin varias regiones.
- **Conjunto de nivel conservativo (`Source/Physics/LevelSet.py`, etapa M1 de `docs/PLAN_MULTIFASE.md`):** `phi` en [0, 1] transportado con Crank–Nicolson y SUPG y
  reinicializado con la ecuación conservativa de Olsson y Kreiss (conserva la integral de `phi` a 1e-15); normal, curvatura, `delta`, longitud de interfaz y espesor.
  Disco ranurado de Zalesak, una vuelta: error L1 sobre el área del disco 0.177 (32²) y 0.140 (48²) en cuadriláteros, 0.157 en triángulos (40²); área a 0.3 %;
  traslación con error L1 que baja 2.3 veces al afinar; curvatura de un círculo a 0.5 %. `Test/test_level_set.py` (9 pruebas). Sin propiedades `rho(phi)`, `mu(phi)`
  ni tensión superficial (M2), sin axisimétrico probado ni 3D probado.
- **Llenado multifase fundido–aire (`Source/Physics/MoldFilling.py`, etapa M4a):** `Model(psc=[ff, Phase])` con `MeltAirViscosity` (aire de viscosidad 1e-3 la del fundido, saliendo
  por un contorno a p = 0), Stokes en cada paso y `LevelSet` conservativo para el frente. Rendija 2 × 0.5 con 10 elementos de alto: pendiente de la presión 2.2 % sobre la lubricación,
  ley de potencia 0.85 %, masa 1e-4, frente estacionario con la condición cinemática a 0.09 U. Límite: la pared. El fundido de los nodos de la pared no entra en la integral
  de `phi` y el frente interior va +8 % (+5 % con 20 elementos). `Test/test_mold_filling.py` (5 pruebas). Plano y Q1/P1; sin línea de soldadura, 3D, temperatura ni compresibilidad.
- **Llenado multifase con temperatura (etapa M5):** `Model(psc=[ff, ht, Phase])`, un paso implícito de `u`, `p`, `T` y luego el frente; ley Cross–WLF del fundido con `fields=('T', 'phi')`, `k(phi)`,
  calentamiento viscoso. Rendija de 2 mm con paredes a 50 °C: gradiente de presión a +1.1 % (16 elementos de alto) de `HeleShawFilling` térmico entre 5 y 8 mm, +7 % en los 2 a 5 mm de la entrada;
  isotermo a +0.74 % de la integración exacta; energía de la disipación a −2.75 %; `T` conservada en el frente adiabático. `Test/test_mold_filling_thermal.py` (4 pruebas, ~7 min). Sin `rho(T)`,
  presión en la ley, compresibilidad ni cristalización.
- **Llenado multifase en 3D (etapa M6, parcial):** hex8 con PSPG sin esfuerzo recuperado (`viscous_projection = False`, que en 3D rompía la invariancia en z). Losa con planos de simetría: gradiente a −0.28 % de la lubricación
  (8 elementos de alto); conducto rectangular con la serie exacta: −2.2 % respecto del caudal que entra. `Test/test_mold_filling_3d.py` (2 pruebas, 34 s). La reinicialización amplificaba el ruido de los modos z (sobreimpulso de `phi` en el fundido con `φ(1−φ) < 0`): corregido con el coeficiente recortado y la
  difusión tangencial en 3D; la losa es invariante en z a 1e-14 y su gradiente quedó a −0.28 %. Tubo axisimétrico: gradiente a −0.24 % de Hagen–Poiseuille (`test_axisymmetric_tube`). Sin tetraedros, Taylor–Hood,
  caja gruesa frente a una referencia; térmico 3D solo a mano (`Test/manual/mold_filling_3d_thermal.py`).
- **Viscoelástico no isotermo (`ve.setTemperatureShift`, `ve.setViscousHeating`):** λ y μ_p con a_T(T) (`Rheology.wlf_shift`, `arrhenius_shift`;
  `Fitting.fit_wlf` da C1 y C2), G constante; el calentamiento es `fraction` · τ : ∇u (1: elasticidad entrópica). El solvente lleva su ley en T y
  `flow.setViscousHeating` aparte. Sin desplazamiento vertical (ρT / ρ_ref T_ref = 1); `inelasticEquivalent` no lo incluye. Reómetro capilar
  (`Example_Viscoelastic_NonIsothermal.py`, 49 584 incógnitas, malla gruesa): a 241.6 1/s, ΔT máx. 0.81 K, T de mezcla +0.72 K (cota adiabática
  ΔP / ρ Cp = 2.7 K), caída −0.4 % y pérdida de entrada +2.3 % frente al isotermo; 4–5 iteraciones por tasa. En un capilar de 1 mm el efecto es
  pequeño; en dados de producción, con más caudal y menos conducción, crece. Sin referencia experimental.
- **Deslizamiento en pared (`addBC_SlipLawEdges`, `NavierSlip`, `PowerSlip`):** solo paredes alineadas con los ejes. En el reómetro Giesekus con β = 5×10⁶ Pa·s/m, la caída baja a la
  mitad a 9 s⁻¹ (2.12 frente a 4.24 bar), pero el alcance se queda en 151 s⁻¹ (241 sin deslizamiento): la transición en la esquina es más dura. Parámetros ilustrativos.
- **`converged=True` no garantiza la solución a Wi alto:** Couette reporta convergencia con error en `τ_xx` de 19 % a Wi = 64 con factor 2,
  y de 2.3 % a Wi = 123 con factor 1.3, aunque la solución exacta también satisface el sistema discreto. Es intermitente y depende del
  camino: con factor 1.3 vuelve a la solución correcta en Wi mayores. Hay que vigilar la convergencia en malla y en la continuación.
  `energy_balance` es un indicador de error, no un detector: salta de 1e-13 a 5e-5 en ese Couette, pero una solución buena con 1 % de error
  en malla gruesa da lo mismo, así que ningún umbral los separa.
- Una `b` indefinida también da `b² = c` y es una solución espuria: las rechaza `System.require_admissible`, que antes daba
  «convergido» con un flujo falso.
- La continuación en Wi es necesaria (`setWeissenberg`): desde el reposo Couette falla a Wi = 10. Newton llega más lejos que el
  pseudo-transitorio en estos casos.
- Coste: ~10 incógnitas por nodo más 3–4 por modo. 88 530 incógnitas: 25 s por Wi; 341 600 no terminó un Wi en 5 minutos. El GMRES de
  bloques no sirve aquí (solo `u` y `p`).
- La estimación de Tanner plana, (1 + (N1 / (2 τ_w))² / 2)^(1/4), no se ha contrastado con una fuente: la de tubo, con el exponente 1/6, sí es de Tanner (1970).

### Física y numérica
- **Transitorio lineal sin condiciones en el tiempo:** paso fijo y una factorización. El no lineal, BDF2 y el adaptativo van
  por Newton dentro del paso (`_nonlinear_transient`).
- **Crank-Nicolson:** no es L-estable. Con estados iniciales discontinuos o muy rígidos y pasos grandes los modos de
  alta frecuencia oscilan y decaen despacio (en `Example_2D_Transient.py` los errores con pasos grandes son irregulares
  hasta que el paso es pequeño). Use Euler implícito o un paso menor.
- **Transitorio, precisión:** `Simulation_time_dependent.py` usa `timeStep = 0.05` (valor por defecto). Con Euler
  implícito el error del caso analítico de prueba es 7.5e-2 (medido). Con Crank-Nicolson (`timeDisc = 0.5`) y el mismo
  paso el error es 7.9e-3. Para el ejemplo conviene usar `timeDisc = 0.5` o un paso menor.
- **Radiación:** las temperaturas de entrada son °C. La salida de `Simulation.py` cambió en la Etapa 1
  (extremo ~33 °C, antes ~59.6 °C) porque antes la radiación no usaba Kelvin.
- **Solvers iterativos:** CG solo es válido si la matriz es SPD. Para el flujo, `Preconditioners.SaddlePoint`.
- **No linealidad en el material:** `k(T)` está soportado (`setConductivityLaw`). `rho Cp(T)` no: la masa es constante
  en el θ-método. La ley de `k(T)` debe escribirse con `jax.numpy`.
- **Aristas (2D):** `T_ext` debe ser un número (`h` puede ser un número o una función de la temperatura). Si una esquina
  pertenece a dos aristas con BC distintas, gana la última asignación de Dirichlet.

### 2D y mallas
- Elementos: Q4 y T3 (lineales), Q9 y T6 (cuadráticos). T3 usa una regla de Gauss de 3 puntos (grado 2), suficiente para masa
  y términos lineales; T6, 7 puntos (grado 5); Q9, 3×3.
- **Taylor–Hood (Q9, T6):** la malla lo decide. La presión conserva un valor en todos los nodos, ligado a los vértices
  (`System.restrict_to_linear_subspace`), de modo que `DofLayout`, las salidas y `FlowTerm` no cambian; cuesta incógnitas
  extra de presión, triviales para el solver directo. Galerkin con LSIC, sin PSPG, SUPG ni esfuerzo recuperado. LSIC se
  queda: sin él, la cavidad a Re = 5000 no terminó en 200 s (con él, ~30 s).
- **Elección de elemento en dados:** Taylor–Hood es la opción por defecto para esquinas, contracciones y gradientes
  (10 a 15 veces menos incógnitas en contracción y reómetro). Con un perfil de entrada incompatible con el fluido (parábola
  newtoniana con adelgazamiento) la presión en la propia entrada es singular y Q2 la converge más despacio que Q4: conviene
  medir la caída entre secciones alejadas de la entrada, o alargar el tramo. Newton para además en el piso de redondeo:
  en Taylor–Hood el residuo relativo se queda en ~1e-9 y antes giraba hasta 200 iteraciones.
- **Solver grande:** GMRES con `Preconditioners.SaddlePoint` resuelve 3.15 millones de incógnitas en 276 s (110 iteraciones),
  donde PARDISO se queda sin memoria. Hasta unas 800 000, PARDISO es más rápido (28.6 s frente a 46.9 s). Solo flujo sin otros
  campos y solo probado en Stokes y Carreau, sin inercia. Con igual orden no se ha probado.
- **Taylor–Hood y huecos menores (`Test/test_quadratic_gaps.py`, sin commit):**
  - Canal Re_τ = 395 en Q9/T6: SA 19.99–20.00 (DNS 20.1); SST 19.42–19.48 (1D independiente 19.49), en 13–73 iteraciones. Solo el canal: ver la placa y el escalón en la sección de turbulencia.
  - Especies con reacción frente a la solución exacta: orden 2 en Q4, 3.7 en Q9 y 2.5 en T6 (nodal; no se ha explicado por qué T6 no llega a 3). El SUPG deja la reacción fuera de su residuo.
  - SUPG escalar consistente en cuadráticos (usa la difusión, con `Discretization.hessian`/`laplacian`): capa Pe = 500, T mín −0.10 frente a −0.38 sin SUPG (Q9) y −0.15 frente a −0.62 (T6). Sigue habiendo sobreoscilación. En turbulencia no se usa (`k_in_residual=False`): media ecuación no es un residuo, y creaba un flujo espurio que bajaba U_c⁺ un 10 %.
  - Taylor–Hood con `setStabilization('SUPG')`, opcional: desde 2026-11-08 es SUPG/PSPG (Tezduyar). SUPG solo dejaba mal determinada la presión del vértice de un elemento con todos sus vértices en una pared de Dirichlet (esquinas de mallas T6 y tet10): Kovasznay Re = 1000 en T6, error de presión 0.73 en la esquina de salida (Galerkin 6e-4); Ethier–Steinman 3D en tet10, 10 sobre un rango de 6. Con PSPG: 1.3e-4 y 0.27. Cavidad Re = 5000 en 16²: 103 iteraciones (antes 72) frente a 500 sin converger, y ahora con menos error frente a Ghia que Galerkin: 0.085 (antes 0.243; Galerkin 0.188); en 32², 0.023 (antes 0.060; Galerkin 0.045). Coste a Re moderado en tetraedros: Ethier–Steinman ν = 0.1 en tet10, u con orden 3 pero constante 3 veces la de Galerkin (8³: 1.6e-2 frente a 5.2e-3); en hex27, 2.2e-3 frente a 1.6e-3. Úsese para Re alto.
  - GMRES de bloques con más campos (ILU en los demás): igual que PARDISO, pero las iteraciones crecen con la malla (Ra = 1e4: 95, 98 y 144; SST en Q9: 211). No se midió el tiempo frente a PARDISO.
  - Gráficos: `Mesh.triangulation()` en cualquier elemento, usado por `postProcess2D` y 5 ejemplos, ya ejecutados sin error (el cilindro repite sus valores).
  - Paso adaptativo: un problema lineal ensambla una sola tangente (pulso de calor: 24 → 1) y dt no cambia si crecería menos de 20 %. No lineal, poca mejora: cavidad Re = 400, 17 → 14 tangentes, pero 362 → 406 iteraciones.
- Mallas de gmsh: `Mesh.read_msh` / `Mesh.from_gmsh_model` admiten un solo tipo de elemento de la dimensión de la malla (T3, Q4, T6 o Q9 en 2D; tet4, tet10, hex8 o hex27 en 3D); las mallas mixtas (p. ej. prismas) se rechazan.
  En T3 y Q4 los arcos se aproximan por polígonos (error geométrico O(h²)); T6 y Q9 de gmsh son curvos.
- **3D (fase 0 de [PLAN_3D.md](PLAN_3D.md)):** tet4, tet10, hex8 y hex27 con el orden de nodos de gmsh; cuadratura de tetraedro de
  1, 4 y 14 puntos (grados 1, 2 y 5, pesos positivos) y de Gauss–Jacobi colapsada por encima; `Mesh.generate3DMesh` (cajas de hexaedros
  o de 6 tetraedros de Kuhn por celda), `Mesh.from_gmsh_model`/`read_msh` en 3D (grupos de caras y regiones de volumen),
  `boundary_faces`, normales de cara y `element_size` en 3D (lado del cubo de igual volumen; en tetraedros, el del tetraedro de esquina
  de volumen h³/6, de modo que la celda partida da su lado, como en triángulos), VTK 3D con la permutación de nodos de VTK para tet10
  y hex27 (comprobada por coordenadas, sin abrirla en ParaView). Calor estacionario ya resuelve en hex8 y tet10 sin cambios de física
  (prueba manual, sin suite). **Fase 1 (calor, especies, Darcy) hecha** sin cambios de física salvo las condiciones dadas como
  función, que tomaban `coor[:2]`; ver la fila de `Test/test_3d_scalars.py`. **Coste medido** (`Test/manual/heat_3d_scaling.py`,
  Poisson en el cubo): con PARDISO, ~18 KB por nodo (hex8 358 k nodos: 36 s y 6.4 GB; tet10 329 k: 37 s y 5.9 GB), casi todo de la
  factorización: la discretización ocupa 1.4 GB en el caso tet10 y CG + AMG lo resuelve en 14 s con 0.8 GB. CG + AMG gana a PARDISO
  desde 9 k nodos en 3D, de modo que `Method=auto` elige CG + AMG en sistemas escalares simétricos 3D desde 10 000 incógnitas
  (`ITERATIVE_SCALAR_3D`); los no simétricos y los de flujo conservan los umbrales 2D, sin medir en 3D. El ensamblaje por bloques
  no hace falta todavía en escalares. **Fase 2 (Stokes, Navier–Stokes) hecha** (fila de `Test/test_3d_flow.py`). Cambios: la normal
  de las condiciones de simetría y salida se toma del eje en que la faceta es plana (servía solo para aristas); los modos rígidos del
  precondicionador de bloques en 3D (3 traslaciones y 3 giros); en 3D la proyección L2 de los elementos cuadráticos usa CG + Jacobi sobre
  la masa consistente en vez de su LU (12 de 32 s de un Stokes con 31 k tet10); `generate3DMesh(..., origin=)`. `addBC_SlipLawEdges`
  rechaza el 3D (fase 3). **Coste** (`Test/manual/stokes_3d_scaling.py`, conducto): PARDISO 27 s y 4.7 GB con 180 k incógnitas, 129 s y
  11.6 GB con 332 k; GMRES + bloques 19.9 s y 0.8 GB con 180 k, 67 s y 5.1 GB con 551 k, 139 s y 8.9 GB con 1.09 millones (83 iteraciones). `Method=auto` pasa a los bloques desde 120 000
  incógnitas en 3D (`ITERATIVE_FLOW_3D`), medido solo en Stokes. El ensamblaje por bloques de elementos sigue sin hacer: con el solver
  iterativo el techo con 33 GB queda en unos 3–4 millones de incógnitas. **Revisión del 2026-11-08** (`tracemalloc` por fases): lo que
  pesa no son los arrays de elemento sino las copias de la matriz global (la de `System`, la restringida de Taylor–Hood, la de Dirichlet, la
  del solver y su parte libre: 0.3–0.4 GB cada una con 332 k incógnitas) y la jerarquía del AMG (pico del montaje del precondicionador).
  Cambios: `mesh.boundary_faces` ya no construye una `Discretization` (topología vectorizada con `np.unique` y guardada en la malla: la malla
  de 1.09 M incógnitas pasa de 24 a 5.6 s); el acoplamiento de presiones sin LIL; AMG con suavizado `jacobi` en 3D (3.1 → 2.0 GB con 332 k,
  mismo tiempo, 100 iteraciones en vez de 79; en 2D sigue `energy`); `scatter_matrix` por tramos con índices int32 (no bajó el pico). Con
  1.09 M incógnitas: 142 s y 9.3 GB (antes 139 s y 8.9 GB: el resto es ruido de la medida). Navier–Stokes con bloques
  (`Test/manual/navier_stokes_3d_block.py`, Ethier–Steinman tet10 16³, 144 k incógnitas): ν = 0.1, 63 s y 2.1 GB frente a 81 s y 5.7 GB de
  PARDISO (92–167 iteraciones); ν = 0.01 con SUPG/PSPG, 320 s frente a 150 s (las iteraciones llegan a 1000), aunque con 2.5 veces menos
  memoria: con convección fuerte los bloques pierden en tiempo. La siguiente palanca de memoria es no guardar a la vez varias copias de la
  matriz global. **Fase 3 (fluidos de polímeros) hecha** (fila de `Test/test_3d_polymer.py`): `compressible_law` en cualquier dimensión
  y `addBC_SlipLawEdges` en 3D con la ley isótropa en el plano de la pared, τ = τ(|u_s|) u_s/|u_s|. **Defecto de PARDISO encontrado y
  corregido:** con su emparejamiento ponderado por omisión (`iparm(13)`, matrices no simétricas) dejaba residuos relativos de 1e-6 a 1e3
  en puntos de silla de Taylor–Hood 3D (dado ancho de hex27, 28 pivotes perturbados) donde SuperLU da 1e-15; el dado W/H = 8 ya salía
  contaminado (u central 0.99830 en vez de 0.99999). Ahora toda solución de PARDISO comprueba su residuo (`DirectSolver.checked_pardiso`): por
  encima de 1e-10 refina con la misma factorización (hasta 3 pasos, barato); si sigue por encima de 1e-6, refactoriza sin emparejamiento
  (1.8e-13 en ese caso) y usa esa factorización solo si da un residuo bueno o si la respuesta de PARDISO es peor que x = 0 (residuo relativo mayor que 1:
  la contracción plana en losa dio 1.5e3, y sin emparejamiento 2e-6). Si tampoco lo da, la matriz es casi singular y se conserva la
  respuesta de PARDISO, como antes, con aviso en el log: un primer intento que pasaba a SuperLU (umbral 1e-9) cambió la trayectoria de
  Newton de sistemas viscoelásticos mal condicionados (residuos de 1e-7 a 3e-2 con todos los solvers), rompió una prueba validada y,
  con una fuga de factorizaciones de PARDISO no liberadas, agotó la memoria; ambos corregidos (las factorizaciones descartadas se liberan).
  **Fase 4 (viscoelástico) hecha** (fila de `Test/test_3d_viscoelastic.py`): en 3D la raíz b tiene 6 componentes (xx, xy, xz, yy, yz, zz)
  y la antisimétrica que la mantiene simétrica sale del sistema 3 × 3 (tr b I − b) ω = axial(b Lᵀ − L b), que en flujo plano da la forma
  cerrada 2D; DEVSS-G con 9 componentes; entradas, salida, energía, esfuerzo y la comprobación de definición positiva (autovalores de b
  en cada nodo) en 3D; las rutas 2D y axisimétrica no cambian. Coste: el conducto de 8 × 6 celdas de sección con 19 incógnitas por nodo
  (u 3, p 1, b 6, G 9) son 21 k incógnitas y 36 s la solución estacionaria completa con PARDISO. **Pendientes de la fase 4, hechos**:
  no isotermo, difusión artificial, varios modos y PTT en flujo 3D (iguales al 2D), solver de bloques con b y G (igual a PARDISO; con 21 k
  incógnitas, 47 s frente a 37 s) y contracciones: la plana en losa 3D da la C del 2D a 1.7e-4; la cuadrada 4:1 (un cuarto, hex27 con 2 × 2
  celdas por cuarto del canal estrecho, malla no convergida) cuesta 149 k incógnitas, 630 s y 6.2 GB con De = 0.1 (bloques, 550–1080
  iteraciones de Krylov por paso de Newton), y su pérdida de presión en exceso baja un 22 % respecto de la newtoniana, la misma tendencia
  que la plana en 2D (C de 0.374 a 0.306): sin referencia 3D, es un estudio de coste, no una validación. Para validar la contracción
  cuadrada harían falta mallas mucho más finas (millones de incógnitas) y datos publicados tomados de la fuente.
  **Fase 5 (turbulencia) hecha** (fila de `Test/test_3d_turbulence.py`): `wall_distance` mide en 3D la distancia exacta a los
  triángulos de las caras de pared (cuadriláteros y caras cuadráticas partidos por todos sus nodos); las leyes de SA (vorticidad
  √(2 W:W)) y SST en cualquier dimensión. En el conducto cuadrado, el orden igual (hex8 con PSPG, mismas incógnitas) da la misma u_máx
  (14.07 frente a 14.05 de hex27) pero un flujo secundario espurio de 4e-5 y un 0.4 % de error en el equilibrio de fuerzas, efecto de
  su estabilización; Taylor–Hood los deja en 2e-16 y 1e-8. Sin probar en 3D: SST en el conducto, flujos turbulentos con
  desprendimiento (escalón 3D) y la placa plana 3D.
  **Fase 6 (llenado 3D) hecha con Hele-Shaw sobre la superficie media** (decisión del usuario, frente a Navier–Stokes de dos fases):
  `Discretization` admite elementos 2D con tres coordenadas (métrica JᵀJ, gradiente tangencial dN/dξ (JᵀJ)⁻¹ Jᵀ, normales de las aristas en
  el plano de su elemento; se activa solo si las coordenadas fuera del plano del elemento no son todas nulas, así que las mallas 2D no
  cambian); `Mesh.from_gmsh_model(surface=True)` / `read_msh(..., surface=True)`; `HeleShawFilling` toma el espesor y las regiones como
  f(x, y, z). Todo lo de Hele-Shaw (térmico, empaque, compresible, cristalización) funciona sobre la superficie sin otros cambios.
  `Example_Filling_Box_3D.py`: caja abierta 100 × 60 × 20 mm con un nervio (base 2, paredes 1.5, nervio 1 mm), POLYFORT no isotermo,
  1850 nodos, 29 min nodo a nodo y 83 s con `batch=0.1` (desde la fase 0 de inyección): presión de entrada 24.3 MPa, capa congelada media 32.5 %, el nervio se llena entre 0.26 y
  0.89 s y lo último es el borde de la pared opuesta a la entrada; una demostración, sin medidas con que compararla. Límites: el modelo de
  plano medio no resuelve el flujo a través del espesor (zonas gruesas, uniones con radio, el efecto fuente del frente), las uniones en T
  se tratan como aristas compartidas sin pérdida propia, y el avance de un nodo por paso hace lentas las piezas grandes (resuelto en la
  fase 0 del plan de inyección, abajo).
  **Inyección, fase 0 (`docs/PLAN_INYECCION.md`): rendimiento del llenado Hele-Shaw.** Perfil de la pieza del cuaderno (562 nodos,
  39.5 s): un paso por nodo (555 pasos), con el kernel de la fluidez 33 %, la temperatura 27 % y SuperLU 22 %; el coste total crecía
  como N². Cambios: (1) `fill(batch=f)`: cada paso dura hasta que se llena la fracción f de los nodos del frente; los que se llenan
  antes pasan su exceso a los vecinos no llenos por la conductancia h³ del hueco (o a los abiertos más cercanos por el grafo, si no
  tienen), y ese traspaso entra en la convección de la temperatura con las celdas del nodo de origen: masa y energía exactas; el
  exceso cuenta solo por encima del redondeo (los nodos empatados se llenan juntos, como antes). (2) La convección de las celdas con
  BiCGSTAB sobre las filas escaladas por su diagonal (matriz M, unas 10 iteraciones; SuperLU crecía con el frente; sin escalar, las
  celdas casi vacías quedaban mal resueltas, hasta 1.3 K). (3) Ensamblaje con el patrón CSR y la posición de cada entrada calculados
  una vez (`np.bincount`). (4) El kernel jax de la fluidez solo en los elementos con fundido, en tamaños nel/2^k para compilar pocas
  formas. (5) `t_end` con tolerancia de redondeo (sin un último paso de 1e-13 s). Con `batch=0` (por omisión) el resultado es el del
  código anterior a 2e-10 K y 1e-14 en presión. El llenado compresible (y el empaque) siguen nodo a nodo: con lotes y un fundido casi
  incompresible la presión divergía (un nodo lleno antes del final del paso no puede pasar su exceso sin comprimirse), así que lo
  rechaza. Escalado de la pieza con lote 0.1 (`Test/manual/hele_shaw_scaling.py`): 562, 1209, 2370, 4450, 8811 y
  16450 nodos en 11, 22, 54, 136, 358 y 947 s (128 a 693 pasos, ~√N; tiempo ~N^1.35; memoria 0.26 a 0.61 GB), presión de entrada de
  18.33 a 17.56 MPa con la malla; a 3.5 mm, nodo a nodo con el código nuevo, 2359 pasos y 396 s (7.3 veces más). El kernel de la
  fluidez y Newton (unas 6 iteraciones por paso desde la presión anterior) dominan ahora.
  **Inyección, fase 1 (`docs/PLAN_INYECCION.md`): piezas desde CAD, doble superficie.** `Source/Pre_processing/DualDomain.py` toma un
  sólido de gmsh (`DualDomain.from_step(path, size, scale=1e-3)` lee STEP/IGES/BREP con OpenCASCADE, o `from_gmsh_model()`), malla su
  superficie, orienta cada cara del CAD hacia fuera (paridad de los cruces de un rayo) y mide con un rayo hacia dentro desde cada
  triángulo la distancia a la cara de enfrente. Una cara es piel si la mayoría de sus rayos acaban en una cara antiparalela (30°) y su
  mediana es menor que su ancho 2A/P; las demás son bordes (el canto de una placa, la cima y los extremos de un nervio). Un triángulo de
  piel cuyo rayo acaba en un borde o mide más de dos veces la mediana de su cara (la base bajo un nervio, la pared exterior junto a la
  base) toma la media de sus vecinos. Enlaces: cada nodo de piel, por un rayo según su normal (o el punto más cercano de un triángulo de
  enfrente a menos de 1.5 espesores), se enlaza al punto opuesto. `HeleShawFilling.from_dual_domain`: cada piel lleva medio espesor
  (`share=0.5` escala la medida: volumen, flujo y calor), y cada enlace conduce c (p_i − Σ w_k p_k), con c = 20 veces el mayor
  diagonal en el plano de sus nodos; el flujo de los enlaces entra en la convección de la temperatura. Dos formulaciones descartadas
  por las pruebas: un laplaciano i–k con los pesos (conducía entre los nodos del triángulo a través de i: un atajo que dejaba la
  presión de una tira un 85 % baja), y la penalización con los nodos vacíos del triángulo (no es una M-matriz: nodos llenos cerca del
  frente quedan algo bajo cero, y un enlace desde un nodo vacío sacaba fundido de nodos vacíos, 12 % de masa creada con c = 100). Ahora
  los enlaces salen solo de nodos llenos, al punto opuesto por los nodos llenos de su triángulo, o, si no tiene, como salida c p_i hacia
  sus nodos vacíos (así cruza el fundido a una piel vacía, con la entrada en una sola piel). Masa a 1e-13 con cualquier c.
  `Example_Filling_Box_STEP.py`: la caja de `Example_Filling_Box_3D.py` construida como sólido, escrita a STEP y leída: 12 caras de
  piel, 4 de borde, 3786 nodos, unos 4 min con `batch=0.1`, y el mismo llenado que la superficie media (arriba en la tabla).
  **Sin hacer en la fase 1:** el llenado compresible y el empaque con enlaces (los rechazan), entradas puntuales en una cara (la entrada
  sigue siendo un conjunto de aristas del contorno de las pieles), los nodos de las esquinas de 90° y de la raíz de los nervios sin
  enlace (unidos solo en el plano: 314 de 3786 en la caja), cuñas medidas por cada piel con su propia normal (h cos θ en la inclinada), y
  piezas gruesas (más gruesas que anchas: no hay paredes delgadas que medir).
  **Inyección, fase 2 (`docs/PLAN_INYECCION.md`): sistema de alimentación.** `Source/Physics/Runners.py`: `TubeFluidity` (q = S(R, G) G,
  S = π/2 ∫ r³/η dr con γ̇ η = r G / 2, tabulada en log q, log G y prolongada con las pendientes de sus extremos) y `RunnerSystem`
  (nodos, tramos de tubo divididos en elementos, la entrada de la máquina con su caudal, entradas a la cavidad: un tubo corto con su
  diámetro y su longitud hasta el nodo de la cavidad más cercano a un punto, sin volumen; varias entradas desde un nodo hacen una entrada
  en abanico). `HeleShawFilling.addRunners(system)`: una sola presión para la cavidad y la red (cavidad primero), Newton con la tangente
  exacta de q(G) de cada tubo y búsqueda lineal (el caudal de un fundido pseudoplástico en un tubo, q ∝ Δp^(1/n), es muy convexo: desde un
  nodo recién lleno, a presión cero, el paso completo se pasa por órdenes de magnitud; sin la búsqueda, 50 iteraciones sin converger); un
  tubo en reposo se evalúa a una millonésima del mayor gradiente de la red (S → 0 en reposo con ley de potencia: tangente singular). Los
  nodos de la red se llenan con los mismos volúmenes de control (π R² L / 2 a cada extremo), de modo que el frente corre por los canales y
  entra a las cavidades por sus entradas; con lotes, ningún nodo de la red se pasa de lleno dentro de un paso. La temperatura es solo de
  la cavidad: el fundido entra por las entradas a la de inyección (un canal caliente, o un canal cuyo enfriamiento se desprecia).
  `Example_Family_Mold.py`: dos placas de 60 y 100 mm; con ramas iguales la pequeña se llena 0.128 s antes; ensanchar la rama de la grande
  apenas ayuda (las entradas y las placas tienen casi toda la resistencia: solo equilibraba cuando la rama, de 17 mm, tardaba en llenarse);
  estrechar la de la pequeña, con la secante, equilibra con 2.77 mm.
  **Sin hacer en la fase 2:** el canal frío (capa congelada en el radio y la temperatura del fundido en la red), el llenado compresible y el
  empaque a través de la red (ahora los rechaza: la congelación de la entrada, que fija el fin del empaque, queda para entonces), secciones
  trapezoidales o semicirculares, y el volumen y la pérdida de las entradas en abanico reales (aquí tubos sin volumen). **Falta:** ensamblaje por bloques de elementos (todos los arrays siguen enteros en memoria), las físicas en
  3D (fases 1–5) y la reorientación de hexaedros de gmsh con jacobiano negativo (los tetraedros sí se reorientan; la integración usa
  |det J| y no se ha visto un caso que la necesite).
- `Model.region_field` asigna coeficientes por región física (`mesh.regions`, índices de
  elemento); no leyes de viscosidad distintas por región. Con igual orden, un salto de viscosidad no se ha probado (el esfuerzo
  recuperado de la PSPG lo promedia); con Taylor–Hood, Couette de dos capas es exacto.
- SUPG sobre triángulos reduce mucho las oscilaciones pero no las elimina (no es monótono con flujo oblicuo a la malla).

### Solvers y salida
- En mallas hasta 160 mil incógnitas PARDISO sigue siendo tan rápido como CG + AMG (el ensamblado domina): el beneficio de AMG
  son las iteraciones casi constantes y la memoria, que importan en mallas mayores.
- AMG (aglomeración suavizada) está pensado para difusión simétrica; con convección fuerte o varios campos acoplados puede
  necesitar más iteraciones o GMRES/BiCGSTAB. El precondicionador de bloques solo sirve para el flujo solo.
- La salida es VTK XML, en ASCII o binario base64 (`write_vtu(..., binary=True)`, por omisión en mallas 3D); no hay XDMF/HDF5 ni datos por celda.
- Posprocesado (`docs/PLAN_POSPROCESADO.md`): `sample`/`line`/`history` interpolan linealmente sobre los vértices de las celdas (en T6/Q9/tet10/hex27 es una
  aproximación a trozos) y no sirven sobre superficies no planas en el espacio (`NotImplementedError`); `flow()` es 2D; `animate_filling` muestra los
  campos finales a medida que llega el frente; los presets de contracción y alabeo no existen; el MP4 necesita `imageio-ffmpeg`; la búsqueda de puntos
  recorre las cajas de todos los símplices, lenta con cientos de miles y miles de puntos.
- La factorización se reutiliza si la matriz es idéntica. En transitorio no lineal se conserva entre iteraciones y pasos
  (`reuseTangent=True`); en estacionario no lineal cada iteración de Newton refactoriza.
- **Residuo y tangente compilados del flujo (2026-11-13 y 14, fase B de [PLAN_RENDIMIENTO_GPU_ML.md](PLAN_RENDIMIENTO_GPU_ML.md)):**
  el residuo de `FlowTerm` sale de `Source/Physics/FlowKernel.py` (las mismas expresiones con `jax.numpy`, compiladas) y la
  tangente es su derivada automática por elemento; `FlowTerm.compiled = False` deja la ruta numpy. Cavidad Re = 400: transitoria
  BDF2 (49 923 incógnitas) 42.2 → 20.8 s, estacionaria 20.2 → 16.2 s; conducto 3D hex27 con Cross 36.9 → 24.4 s; la rendija Q4
  con esfuerzo recuperado no cambia (dominan sus productos dispersos). `FactorizedSolver` mide el refinamiento de PARDISO en la
  primera solución de cada factorización y lo omite en las siguientes si no cambia la solución (`refine_on_demand`). **Defecto
  corregido:** entre los commits `641ad6b` y `6a9de71` ese refinamiento se hacía fuera de PARDISO y no reparaba las soluciones
  de los puntos de silla de Taylor–Hood.
- **Contracciones estructuradas de `GradientLawTerm` (2026-12-10, fase B.4):** la conformación viscoelástica, la turbulencia, el
  compresible y las leyes de usuario contraen las derivadas de su ley con la base por nodo (N, ∂N/∂x) en un núcleo compilado
  (`Source/Simulation/LawKernel.py`) en lugar de la base densa `W`, que hacía nc veces el trabajo. `GradientLawTerm.compiled = False`
  deja la base densa. Cilindro viscoelástico 22 → 17 s, contracción plana 18 → 15 s, conducto 3D viscoelástico 99 → 63 s; en mallas
  pequeñas (canal SA) la compilación cuesta unas décimas de segundo más. `Test/test_law_kernel.py` (6 pruebas, 1e-12). Los cuerpos
  móviles y el marco rotatorio usan todavía la ruta numpy del flujo.
- **Convección de campos compilada y productos dispersos en hilos (2026-11-16, fase B.3):** `FieldConvectionTerm` (calor, especies
  y turbulencia convectados) delega en `Source/Physics/FieldKernel.py`, residuo con `jax.numpy` y tangente por derivada
  automática (`FieldConvectionTerm.compiled = False` deja numpy); los productos no locales de la tangente del flujo usan
  `SparseTools.matmat` (bloques de filas en hilos, misma matriz). Rendija Cross–WLF con calor: 24.5 → 21.8 s (Q4) y 23.4 → 20.1 s
  (Taylor–Hood), medidas el mismo día. `Test/test_flow_kernel.py` (10 pruebas).
- **Newton se para en el piso de redondeo (2026-11-14):** si la búsqueda de línea no encuentra descenso dos iteraciones seguidas
  con un residuo ya por debajo de 1e-6 del inicial (o de 1e-7), se da por convergido. En Taylor–Hood las soluciones lineales
  dejan el residuo en ~1e-9 relativo, por encima de la tolerancia, y Newton repetía el paso mínimo hasta que uno completo pasaba
  por azar: la rendija Q9 con calor (21 mil incógnitas) tardaba de 2 a 175 iteraciones en su arranque newtoniano según la
  ejecución (5 a 50 s); ahora 2 a 4. `Test/test_flow_kernel.py::test_newton_stops_at_the_round_off_floor`.
- **Análisis de PARDISO reutilizado (2026-11-12, [PLAN_RENDIMIENTO_GPU_ML.md](PLAN_RENDIMIENTO_GPU_ML.md)):** con valores nuevos
  sobre el mismo patrón (cada tangente de Newton) solo se repite la factorización numérica; el análisis era 1.1 de 2.0 s con
  187 mil incógnitas de Q4 y 3.8 de 4.4 s de Q9. La primera solución con un análisis reutilizado se comprueba (residuo > 1e-10 tras
  refinar → factorización completa, y si esta mejora 10 veces deja de reutilizar). Además la cinemática del flujo se calcula una
  vez por residuo y con `matmul`. Rendija Cross–WLF con calor: 28.3 → 22.1 s (Q4) y 34.9 → 23.8 s (Taylor–Hood); cavidad Re = 400
  estacionaria 26.8 → 20.2 s y transitoria BDF2 71.3 → 41.6 s. En 3D el patrón de la tangente cambia entre iteraciones
  (scipy elimina las entradas que se cancelan) y entonces el análisis se repite; conservarlo sobre el patrón anterior se probó y
  se retiró (rompía la continuación en Wi y la turbulencia en cuadráticos: ver el plan). `Discretization.recovery`
  vectorizado (idéntico bit a bit): 2.68 → 0.33 s con 37 mil nodos.

### Entorno y archivos
- `Logs/`: cada importación de `Source` crea un archivo de log nuevo. Con muchas ejecuciones la carpeta crece.
- `plt.show()` bloquea en `postProcess` y `postProcess2D`. En scripts sin pantalla use `MPLBACKEND=Agg`.
- `Simulation.py` y otros ejemplos definen BC con IDs fijos (`NoE` para la salida). Cambiar la malla exige revisarlos.
- Los cuadernos `.ipynb` no se han actualizado a la API actual.
- `oswald_Hernandez_9_1.py`, `MassTransferSimulation.py` y `Truss_Structures/` no se han revisado.
- `venv/` y `.venv/` están en el repositorio. Conviene ignorarlos en git.

## 3. Historial de cambios relevantes

| Commit | Rama | Contenido |
|---|---|---|
| `8c1fee4` | `backup/vmap-wip` | WIP del ensamblado por lotes con vmap (respaldo, con errores conocidos) |
| `d464fa9` | `test-branch` | Etapa 1: BC correctas, radiación en Kelvin, `solve()`, CG, pruebas analíticas |
| `d7388e3` | `test-branch` | Etapa 2: ensamblado vectorizado 1D |
| `141d15e` | `test-branch` | Etapa 3: Newton con line search, transitorio θ-método |
| `fa50dbe` | `test-branch` | Etapa 4: calor 2D estacionario lineal (Q4) con BC en aristas |

| `d8b1740` | `test-branch` | Documentación, `requirements.txt` y `Example_2D_Poisson.py` |

| `9e295c7` | `test-branch` | Etapa 5: limpieza de código muerto y `run_tests.py` |

| `f2ed5bf` | `test-branch` | Etapa 6a y 6b: base multifísica y transporte de especies |

| `0221dc8` | `test-branch` | Etapa 6c: retirada de la ruta por elemento |

| `2effe82` | `test-branch` | Etapa 7: calor 2D no lineal y transitorio |

| `675e5b4` | `test-branch` | `k(T)`: difusión no lineal con conductividad dependiente de la temperatura |

El acoplamiento calor-masa está en el árbol de trabajo y todavía no está commiteado.

## 4. Próximos pasos propuestos

Ordenados por el valor que aportan al siguiente paso. Cada uno debe llevar sus pruebas.

1. ~~**Limpieza (Etapa 5).**~~ Hecha: código muerto e imports eliminados y `run_tests.py` añadido. Las 19 pruebas
   siguen en verde y `Physics.py` pasó de 980 a 660 líneas.
2. ~~**Etapa 6: base multifísica y especies.**~~ Hecha (6a base, 6b especies, 6c retirada de la ruta por elemento).
   Las siguientes etapas de física (sólidos, fluidos) deben apoyarse en `System`, `DofLayout`, `Operators` y `PointwiseLaw`.
3. ~~**2D no lineal y transitorio (Etapa 7).**~~ Hecha: radiación y `h(T)` en aristas, Newton y transitorio 2D, con
   `Test/test_nonlinear_transient.py` y `Example_2D_Transient.py`. `k(T)` también está hecho (término de difusión no
   lineal). El acoplamiento calor-masa también está hecho (primer paso: Arrhenius con la T del campo y calor de reacción). Siguiente en
   física: sólidos/fluidos (la convección compartida y estabilizada ya está) (`D(T)` y `k(c)` ya están).
4. ~~**Mallas y geometría (Etapa 8).**~~ Hecha: T3 en `Elements.py`, `generate2DMesh` con triángulos, importación de gmsh con
   grupos físicos por nombre, `Test/test_triangles_gmsh.py` y `Example_Gmsh_Geometry.py`. Pendiente: materiales por región,
   elementos de orden superior y 3D.
5. ~~**Escalado de solvers y salida.**~~ Hecha: AMG (`pyamg`), Jacobi e iLU sobre el sistema reducido, `tol`/`maxiter`,
   factorización reutilizada (transitorio lineal y `solve()` repetidos), exportación VTK/PVD. Pendiente: XDMF/HDF5, VTK binario,
   iterativo para sistemas con convección fuerte o varios campos acoplados (AMG por bloques).
6. ~~**Estabilización de convección.**~~ Hecha (SUPG en 1D y 2D).
7. **Fluidos.** Ver [PLAN_FLUIDOS.md](PLAN_FLUIDOS.md): Etapas 9 a 15 y 16a (Spalart–Allmaras) hechas; en curso, la Etapa 17 ([PLAN_ETAPA17.md](PLAN_ETAPA17.md)): Prioridades 1 a 5 hechas, salvo k-ω SST en placa plana.
8. **Extrusión-soplado.** Ver [PLAN_SOPLADO.md](PLAN_SOPLADO.md): membrana axisimétrica hiperelástica (S1), contacto con el molde (S2),
   viscoelasticidad y térmica (S3), parison desde el dado anular (S4), membrana 3D (S5) y alabeo (S6). S1 a S4 hechas y S5 en parte (`Membrane.py`, `Membrane3D.py`, `Parison.py`, `AnnularFreeSurface`; `Test/test_membrane.py`, `Test/test_parison.py`, `Test/test_membrane3d.py`); S6 hecha (`WallWarpage.py` con `WallWarpage3D`, la cristalización en `WallThermal`, `PEAD_soplado.json`; `Test/test_wall_warpage.py`).

## 5. Criterio para cerrar una etapa

- Todas las suites de `Test/` pasan (`python run_tests.py`).
- Un caso de referencia reproduce el resultado anterior o explica la diferencia.
- La documentación de `README.md`, `docs/ARQUITECTURA.md` y esta página se actualiza en el mismo commit.
