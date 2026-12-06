# Plan: malla móvil

Objetivo: un movimiento de malla común a la superficie libre y a los módulos que vengan (llenado con frente libre, interacción fluido–estructura).

Las piezas que dan vueltas completas (tornillos, rotores, rodetes) no mueven la malla: van en `docs/PLAN_DOMINIOS_MOVILES.md` (cuerpos superpuestos a una malla fija).

| Fase | Contenido | Estado |
|---|---|---|
| 1. Núcleo `MeshMotion` | propagación laplaciana y pseudo-sólida desde la frontera, componentes fijadas y deslizantes, incrementos, factorización guardada; `FreeSurface` y `FreeSurface3D` la usan con `motion=` | **hecha** (`docs/fisicas/malla_movil.md`) |
| 2. Calidad y robustez | `quality()`, `element_quality()`, `steps='auto'` con `MeshMotionError` cuando la malla no sigue, `smooth()` con frontera y componentes fijadas, `rebase()`; `FreeSurface(motion_steps='auto')` | **hecha** (`docs/fisicas/malla_movil.md`) |
| 3. ALE transitorio | `Model.moveNodes(xy, dt)` guarda la velocidad de malla; convectan con `u − w` el flujo, la convección de campos (calor, masa, turbulencia) y la conformación viscoelástica; `ale_march` avanza pasos de Euler implícito; ley de conservación geométrica e invariancia de Galileo comprobadas para flujo, calor y viscoelástico | **hecha** (`docs/fisicas/malla_movil.md`); pendiente: BDF2/Crank–Nicolson, convección con velocidad dada, tests de masa y turbulencia |
| 4. Superficie libre completa | tensión superficial como fuerza de membrana (`ff.addBC_FreeSurfaceEdges`; plano, axisimétrico y 3D), gravedad, condición cinemática y paso ALE (`MovingFreeSurface`), tensión superficial semi-implícita estable para cualquier `dt`, línea de contacto con ángulo estático (`addBC_ContactLine`, 2D y axisimétrico); validada con la presión de Laplace, la oscilación de Rayleigh (0.3 %), una onda estacionaria y el casquete de Young (0.1 %) | **hecha** (`docs/fisicas/superficie_libre.md`, sección 9); pendiente: ángulo dinámico e histéresis, línea de contacto 3D, movimiento tangencial de los nodos, test 3D, Marangoni |
| 5. Remallado y transferencia de campos | `remesh_2d` (gmsh, desde el contorno actual con los mismos grupos, tamaño de la malla vieja), `locate`/`transfer` (interpolación con las formas del elemento), `scaled_jacobian` y `march_remeshing` (remalla por calidad o cada N pasos); gota de Rayleigh a través de 4 remallados a 0.3 % | **hecha en 2D** (`docs/fisicas/malla_movil.md`, sección 5); pendiente: 3D, transferencia conservativa de ρ y τ, remallado adaptativo por error |
| 6. Rendimiento | recomputar solo la geometría movida, reutilizar la factorización simbólica | pendiente |

Decisión de la fase 1: `FreeSurface` y `FreeSurface3D` conservan el mapa proporcional como valor por defecto (sus resultados no cambian) y usan `MeshMotion` solo con `motion=`. El mapa proporcional pasará a ser una estrategia más cuando se retire la duplicación.
