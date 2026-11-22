# Conjunto de nivel conservativo (`LevelSet`)

Fuente: `Source/Physics/LevelSet.py`. Es un auxiliar, no una física (sin `part_name`, no entra en `psc`): tiene su propia `Discretization` y avanza un campo nodal `phi` con la velocidad que el llamador le da en cada paso. Es la etapa M1 de [PLAN_MULTIFASE](../PLAN_MULTIFASE.md); su uso final es el frente fundido–aire del llenado de molde (M4).

## 1. Qué representa

`phi = 1` en la fase de interés (el fundido), `phi = 0` en la otra (el aire), interfaz en `phi = 1/2`. El perfil estacionario a través de ella es

`phi = 1 / (1 + exp(-d / eps))`, con `d` la distancia con signo (positiva en la fase 1) y `eps` el espesor (por omisión, la mitad del tamaño medio de elemento).

La normal `n = ∇phi / |∇phi|` apunta hacia dentro de la fase 1; la normal saliente de la fase 1 es `-n`.

## 2. Métodos

- **Transporte:** `∂phi/∂t + u·∇phi = 0` (`u` solenoidal), Crank–Nicolson (`theta = 1/2`) o Euler implícito (`theta = 1`) con SUPG consistente en el tiempo (`ops.supg_terms` con masa). Valor fijo opcional en los nodos de una entrada (`fixed=(nodos, valores)`).
- **Reinicialización conservativa** (Olsson y Kreiss 2005): `∂phi/∂τ + ∇·(phi(1-phi) n) = eps ∇·((∇phi·n) n)`, con la normal proyectada (continua) y congelada en cada paso, y Heun en pseudo-tiempo. Su estado estacionario es el perfil de arriba, y en forma débil con flujo nulo en las paredes conserva la integral de `phi` a redondeo. `dtau = 0.2 h` por omisión (estable hasta ~0.4 h; 0.6 h diverge).
- No se recorta `phi` a [0, 1] por omisión: recortar no es conservativo (en una vuelta de Zalesak añadía un 9 % de área).

## 3. Uso

```python
from Source.Physics.LevelSet import LevelSet

ls = LevelSet(mesh)                                        # epsilon opcional
ls.set_signed_distance(lambda x, y: 0.15 - np.hypot(x - 0.5, y - 0.75))
ls.march(velocidad, dt, n_pasos, reinit_every=1)           # velocidad: (nodos, dim), o función de t
ls.volume(); ls.interface_length(); ls.thickness()
ls.normal(); ls.curvature(); ls.delta()                    # nodales
```

`advance(velocity, dt)` da un solo paso y `reinitialize(steps)` solo reinicializa. La velocidad es nodal `(n, dim)` o en los puntos de Gauss `(nel, ngp, dim)`, a mitad del paso.

## 4. Validación (`Test/test_level_set.py`, 9 pruebas)

| Caso | Resultado |
|---|---|
| Círculo: área, longitud, espesor del perfil | 0.5 %, 0.6 %, 1.10 eps (64²) |
| Normal y curvatura de un círculo | coseno con la radial 0.99993; curvatura 1/R a 0.5 % |
| Reinicialización de un perfil 3 veces más grueso | espesor 1.01 eps en 60 pasos; integral conservada a 2e-15 |
| Traslación uniforme (Q4 y T3) | L1 baja 2.3 veces al afinar de 24 a 48; área a 1e-3 |
| Velocidad dependiente del tiempo (ida y vuelta) | L1 0.022 del área |
| Disco ranurado de Zalesak, una vuelta | L1/área 0.177 (32²), 0.140 (48²), 0.157 en triángulos (40²); área a 0.3 % |
| Valor fijo en una entrada | `phi = 1` llena el canal |

## 5. Límites

Sin `rho(phi)`, `mu(phi)` ni tensión superficial (M2); axisimétrico y 3D no probados (las integrales llevan `r`, la curvatura es solo plana); sin mallas cuadráticas; sin paso adaptativo por CFL; cada paso resuelve con `spsolve` (para mallas grandes hará falta un solver iterativo). La reinicialización conserva `∫phi`, no el área nítida: conviene inicializar con el espesor correcto.
