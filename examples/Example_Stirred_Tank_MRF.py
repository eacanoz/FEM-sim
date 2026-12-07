## Ejemplo: tanque agitado sin deflectores en el marco rotatorio (Source/Physics/RotatingFrame.py, Source/Pre_processing/StirredTank.py)
#
# Tanque de laboratorio de 0.30 m de diámetro, lleno hasta 0.30 m, con una pala plana de dos aspas (d = 0.15 m, altura del aspa 0.06 m) a
# media altura sobre un eje que baja desde la superficie. Líquido viscoso (tipo glicerina: 1260 kg/m3, 1 Pa s). La superficie se toma plana
# (simetría): es la aproximación habitual mientras el vórtice es poco profundo, y el ejemplo estima su profundidad a partir de la presión.
#
# El tanque es redondo, así que el flujo es estacionario visto desde la pala: un solo problema estacionario en el marco que gira con ella (SRF)
# da el régimen permanente, sin marcha en el tiempo. Las paredes del tanque tienen u = 0 y las de la pala y el eje u = Omega x r (velocidades
# absolutas).
#
# Resultado: el número de potencia Np = P / (rho N^3 d^5) frente al número de Reynolds Re = rho N d^2 / mu y las correlaciones de tanques sin
# deflectores de Nagata (1956) y de Kamei et al. (1995, 1996); el perfil de velocidad tangencial, la circulación secundaria que bombea la pala
# (dos lazos, arriba y abajo) y la depresión de la superficie, que dice cuándo el vórtice llegaría a la pala (por eso los tanques llevan
# deflectores).
#
# Parámetros: python Example_Stirred_Tank_MRF.py

import logging
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.Extruder import field_at
from Source.Physics.RotatingFrame import nagata_power_number, kamei_power_number, power_number, reynolds_number
from Source.Pre_processing.StirredTank import PaddleTank
from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)

RHO, MU, G = 1260.0, 1.0, 9.81
tank = PaddleTank(T=0.30, d=0.15, b=0.06, thickness=0.009, shaft_radius=0.0075)
t0 = time.perf_counter()
mesh = tank.mesh(fine=0.009, coarse=0.03, order=2)          # Taylor-Hood: velocidad cuadrática, presión lineal
print(f"Malla: {mesh.getNoN()} nodos, {mesh.getNoE()} tetraedros cuadráticos ({time.perf_counter() - t0:.1f} s)", flush=True)


def solve(rpm, initial=None):

    omega = 2.0 * np.pi * rpm / 60.0
    model = Model(name='tanque', dim=3, mesh=mesh, mat=material('glicerina', miu=MU, rho=RHO), psc=ff)
    flow = model.physics
    flow.setInertia(True)
    frame = flow.addRotatingFrame(omega, (0.0, 0.0, 0.0))                # todo el tanque gira con la pala (SRF)
    flow.addBC_NoSlipEdges(tank.walls(mesh))
    flow.addBC_SymmetryEdges(tank.surface(mesh))
    impeller = tank.impeller(mesh)
    flow.addBC_VelocityEdges(impeller, frame.wall_velocity)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    if initial is not None:                                              # arranque desde la velocidad anterior, escalada
        flow.var['u'].updateField(initial)
    model.solve()
    torque = flow.boundaryTorque(impeller, (0.0, 0.0, 0.0))
    power = -torque[2] * omega
    return model, flow, frame, power


# ----- curva de potencia -----
reynolds = (1.0, 3.0, 10.0, 30.0, 100.0)
runs = {}
previous = None                                   # (rpm, velocidad) del caso anterior: punto de partida del Newton
for Re in reynolds:
    rpm = 60.0 * Re * MU / (RHO * tank.d ** 2)
    t0 = time.perf_counter()
    model, flow, frame, power = solve(rpm, None if previous is None else previous[1] * rpm / previous[0])
    previous = (rpm, np.array(flow.var['u'].values))
    Np = power_number(power, RHO, rpm, tank.d)
    runs[rpm] = dict(Re=Re, model=model, flow=flow, frame=frame, power=power, Np=Np)
    print(f"Re = {Re:5.0f} ({rpm:6.1f} rpm): P = {power:7.3f} W, Np = {Np:6.2f}; Nagata {float(nagata_power_number(Re, tank.d, tank.T, tank.b)):6.2f}, "
          f"Kamei {float(kamei_power_number(Re, tank.d, tank.T, tank.b)):6.2f} ({time.perf_counter() - t0:.0f} s)", flush=True)

# ----- campos del caso de mayor Re -----
rpm = max(runs)
case = runs[rpm]
N = rpm / 60.0
tip = np.pi * N * tank.d
radii = np.linspace(0.0, tank.T / 2, 60)

# velocidad tangencial a media altura, a 45 grados de las aspas, y en la superficie
profiles = {}
for label, z in (('a la altura de la pala', tank.clearance), ('en la superficie', tank.H * 0.999)):
    angle = np.pi / 4
    pts = np.stack([radii * np.cos(angle), radii * np.sin(angle), np.full_like(radii, z)], axis=-1)
    u = field_at(case['model'], pts)
    profiles[label] = (-pts[:, 1] * u[:, 0] + pts[:, 0] * u[:, 1]) / np.maximum(radii, 1e-12)

# presión en la superficie -> profundidad del vórtice (superficie libre de pendiente pequeña)
surface = np.stack([radii, np.zeros_like(radii), np.full_like(radii, tank.H * 0.999)], axis=-1)
p_surface = field_at(case['model'], surface, field='p')
liquid = ~np.isnan(p_surface)                     # fuera del eje
height = (p_surface - p_surface[liquid][0]) / (RHO * G)
depth = height[liquid][-1]
print(f"{rpm:.0f} rpm: depresión de la superficie entre la pared y el eje {depth * 1e3:.1f} mm (líquido de {tank.H * 1e3:.0f} mm, pala a "
      f"{(tank.H - tank.clearance - tank.b / 2) * 1e3:.0f} mm de la superficie)")

# circulación secundaria en el plano vertical a 90 grados de las aspas (x = 0)
ys = np.linspace(-tank.T / 2 * 0.98, tank.T / 2 * 0.98, 41)
zs = np.linspace(0.005, tank.H * 0.995, 41)
Y, Z = np.meshgrid(ys, zs)
plane = np.stack([np.zeros(Y.size), Y.ravel(), Z.ravel()], axis=-1)
u_plane = field_at(case['model'], plane).reshape(Y.shape + (3,))
u_theta = -u_plane[..., 0] * np.sign(Y)               # en x = 0, e_theta = (-sign(y), 0, 0)

# ----- figura -----
fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
ax = axes[0, 0]
Re_curve = np.logspace(-0.3, 2.3, 100)
ax.loglog(Re_curve, nagata_power_number(Re_curve, tank.d, tank.T, tank.b), 'k-', label='Nagata (1956)')
ax.loglog(Re_curve, kamei_power_number(Re_curve, tank.d, tank.T, tank.b), 'k--', label='Kamei et al. (1995, 1996)')
ax.loglog([runs[k]['Re'] for k in runs], [runs[k]['Np'] for k in runs], 'C3o', ms=8, label='marco rotatorio (3D, Taylor-Hood)')
ax.set_xlabel('Re = ρ N d² / μ'); ax.set_ylabel('Np = P / (ρ N³ d⁵)'); ax.grid(True, which='both', alpha=0.3); ax.legend()
ax.set_title('Curva de potencia, tanque sin deflectores')

ax = axes[0, 1]
for label, values in profiles.items():
    ax.plot(radii / (tank.T / 2), values / tip, label=label)
ax.axvline(tank.d / tank.T, color='0.6', ls=':'); ax.text(tank.d / tank.T + 0.01, 0.03, 'punta de la pala', color='0.4', transform=ax.get_xaxis_transform())
ax.set_xlabel('r / R del tanque'); ax.set_ylabel('u_θ / (π N d)'); ax.grid(True); ax.legend()
ax.set_title(f'Velocidad tangencial, Re = {case["Re"]:.0f} ({rpm:.0f} rpm)')

ax = axes[1, 0]
cs = ax.contourf(Y * 1e3, Z * 1e3, u_theta / tip, levels=20, cmap='viridis')
fig.colorbar(cs, ax=ax, label='u_θ / (π N d)')
ax.streamplot(Y * 1e3, Z * 1e3, u_plane[..., 1], u_plane[..., 2], color='w', density=1.2, linewidth=0.8)
ax.add_patch(plt.Rectangle((-tank.shaft_radius * 1e3, tank.clearance * 1e3), 2 * tank.shaft_radius * 1e3, (tank.H - tank.clearance) * 1e3,
                           color='0.3'))
ax.add_patch(plt.Rectangle((-tank.thickness / 2 * 1e3, (tank.clearance - tank.b / 2) * 1e3), tank.thickness * 1e3, tank.b * 1e3, color='0.3'))
ax.set_xlabel('y [mm]'); ax.set_ylabel('z [mm]'); ax.set_aspect('equal')
ax.set_title('Plano a 90° de las aspas: giro y circulación secundaria')

ax = axes[1, 1]
ax.plot(radii / (tank.T / 2), height * 1e3, 'C0')
ax.set_xlabel('r / R'); ax.set_ylabel('(p − p junto al eje) / ρ g  [mm]'); ax.grid(True)
ax.set_title(f'Forma del vórtice: {depth * 1e3:.1f} mm de profundidad')

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados_vtk', 'tanque_agitado_mrf.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=110, bbox_inches='tight')
print("Figura:", os.path.abspath(out))
if 'Agg' not in plt.get_backend():
    plt.show()
