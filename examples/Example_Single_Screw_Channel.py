## Ejemplo: característica de un husillo simple (canal desarrollado, Source/Physics/Extruder.py, fase D4)
#
# El canal de un husillo de un filete se desenrolla sobre un plano (modelo de placas de Tadmor) y se resuelve en 3D en el marco del husillo:
# los filetes están quietos y el barril desliza sobre ellos. La celda es un período a través del canal (canal más filete), toda la
# profundidad y una rebanada a lo largo del canal, periódica en las dos direcciones (con salto de presión). Con holgura entre la cresta del
# filete y el barril el fundido se fuga sobre el filete hacia el canal anterior.
#
# Resultado: la característica del husillo, caudal frente al gradiente axial de presión, a 60 rpm,
#   - newtoniano sin holgura, frente a la fórmula de Tadmor con los factores de forma F_d y F_p (debe coincidir);
#   - newtoniano con holgura (la fuga baja el caudal de arrastre y aumenta el retroceso por presión);
#   - ley de potencia con holgura (la característica deja de ser recta: el adelgazamiento favorece el retroflujo a gradiente alto);
# con la potencia por metro de husillo y su balance: potencia = disipación + gradiente · caudal.
#
# Parámetros: python Example_Single_Screw_Channel.py [divisiones a través del canal, 16] [divisiones en la profundidad, 6]

import logging
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Physics.Extruder import ScrewChannel, tadmor_shape_factors
from Source.Physics.Rheology import PowerLaw
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)

NX = int(sys.argv[1]) if len(sys.argv) > 1 else 16
NY = int(sys.argv[2]) if len(sys.argv) > 2 else 6

D = 60e-3                 # diámetro del barril [m]
H = 6e-3                  # profundidad del canal [m]
PITCH = 60e-3             # paso (paso cuadrado: ángulo de hélice 17.66°)
E = 6e-3                  # ancho del filete normal al filete [m]
DELTA = 0.3e-3            # holgura de la cresta [m]
RPM = 60.0
MU = 1000.0               # newtoniano [Pa s]
LAW = PowerLaw(1.0e4, 0.4)  # ley de potencia: mu = K gamma^(n-1), mu(10 1/s) = 4000 Pa s

cases = [('newtoniano, sin holgura', dict(mu=MU)),
         ('newtoniano, holgura 0.3 mm', dict(mu=MU, clearance=DELTA)),
         ('ley de potencia, holgura 0.3 mm', dict(law=LAW, clearance=DELTA))]

# gradiente de cierre newtoniano (caudal nulo, sin holgura): Q_d = Q_p
probe = ScrewChannel(D, H, PITCH, E, mu=MU, nx=4, ny=2)
F_d, F_p = tadmor_shape_factors(probe.W, H)
V_bz = probe.barrel_velocity(RPM)[2]
G_shut = F_d * V_bz / 2.0 * 12.0 * MU / (F_p * H ** 2) / np.sin(probe.phi)
gradients = np.linspace(0.0, 1.2 * G_shut, 7)
print(f"Canal: W = {probe.W * 1e3:.2f} mm, H = {H * 1e3:.1f} mm, ángulo {np.degrees(probe.phi):.2f}°, "
      f"F_d = {F_d:.3f}, F_p = {F_p:.3f}; gradiente de cierre newtoniano {G_shut / 1e6:.2f} MPa/m", flush=True)

results = {}
for name, options in cases:
    start = time.perf_counter()
    channel = ScrewChannel(D, H, PITCH, E, nx=NX, ny=NY, n_gap=3, n_flight=6, **options)
    results[name] = [channel.solve(RPM, G) for G in gradients]
    print(f"{name}: {time.perf_counter() - start:.0f} s", flush=True)
    for G, r in zip(gradients, results[name]):
        balance = r['power'] / (r['dissipation'] + G * r['Q']) - 1.0
        line = (f"  G {G / 1e6:5.2f} MPa/m: Q {r['Q'] * 1e6:7.3f} cm3/s, fuga {r['leakage'] * 1e6:+.3f} cm2/s, "
                f"potencia {r['power']:7.1f} W/m (balance {balance:+.0e})")
        if 'Q_tadmor' in r and not options.get('clearance'):
            line += f", Tadmor {r['Q_tadmor'] * 1e6:7.3f} ({r['Q'] / r['Q_tadmor'] - 1:+.1e})" if abs(r['Q_tadmor']) > 1e-9 else ""
        print(line, flush=True)

# ----- figura -----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
tadmor = np.array([r['Q_tadmor'] for r in results[cases[0][0]]])
ax1.plot(gradients / 1e6, tadmor * 1e6, 'k-', label='Tadmor (sin holgura)')
for (name, _), marker in zip(cases, 'osd'):
    ax1.plot(gradients / 1e6, [r['Q'] * 1e6 for r in results[name]], marker, label=name)
    ax2.plot(gradients / 1e6, [r['power'] for r in results[name]], marker + '-', label=name)
ax1.axhline(0.0, color='0.6', lw=0.8)
ax1.set_xlabel('gradiente axial de presión [MPa/m]'); ax1.set_ylabel('caudal [cm³/s]'); ax1.grid(True); ax1.legend()
ax1.set_title(f'Característica del husillo, D = {D * 1e3:.0f} mm, {RPM:.0f} rpm')
ax2.set_xlabel('gradiente axial de presión [MPa/m]'); ax2.set_ylabel('potencia [W por m de husillo]'); ax2.grid(True); ax2.legend()
ax2.set_title('Potencia del barril')
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados_vtk', 'husillo_simple_caracteristica.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=110)
print("Figura:", os.path.abspath(out))
if 'Agg' not in plt.get_backend():
    plt.show()
