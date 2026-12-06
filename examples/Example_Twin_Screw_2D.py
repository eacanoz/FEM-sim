## Ejemplo: sección 2D de una extrusora de doble husillo corrotante (cuerpos superpuestos, Source/Physics/MovingBody.py)
#
# Dos husillos bilobulares autolimpiantes (perfil de Booy) giran en el mismo sentido dentro de un barril en ocho. La malla es la del barril y
# no cambia. Los husillos son regiones que se mueven sobre ella y fuerzan la velocidad del sólido rígido. La masa fundida es newtoniana y
# reptante, así que la velocidad en cada instante depende solo de la posición de los husillos: medio giro (el período de un perfil de dos
# filetes) se describe con problemas estacionarios en ángulos sucesivos (quasi_steady_sweep), sin integrar en el tiempo.
#
# Resultado: la velocidad en 4 ángulos y el par de cada husillo frente al ángulo, con la potencia del par de husillos. En 2D no hay flujo
# axial: es el arrastre en el plano de la sección, el que mezcla en la zona de engrane.
#
# Parámetros: python Example_Twin_Screw_2D.py [tamaño de malla en mm, 0.6 por defecto] [número de ángulos, 9]

import logging
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
import gmsh

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Pre_processing import Shapes
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.MovingBody import MovingBody, RigidMotion, quasi_steady_sweep
from Source.enums import StudyType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)

SIZE = float(sys.argv[1]) * 1e-3 if len(sys.argv) > 1 else 0.6e-3
N_ANGLES = int(sys.argv[2]) if len(sys.argv) > 2 else 9

R = 19e-3                 # radio de la cresta del husillo [m]
C = 32e-3                 # distancia entre ejes [m] (C/R = 1.68)
RB = 20e-3                # radio del barril [m]: holgura de 1 mm en la cresta
FLIGHTS = 2
RPM = 100.0
OMEGA = 2.0 * np.pi * RPM / 60.0
MU = 1000.0               # viscosidad de la masa fundida [Pa s]

# ----- barril en ocho -----
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
try:
    occ = gmsh.model.occ
    occ.fuse([(2, occ.addDisk(0, 0, 0, RB, RB))], [(2, occ.addDisk(C, 0, 0, RB, RB))])
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", SIZE)
    gmsh.option.setNumber("Mesh.MeshSizeMin", SIZE)
    gmsh.model.mesh.generate(2)
    mesh = Mesh.from_gmsh_model()
finally:
    gmsh.finalize()
print(f"Malla: {mesh.getNoN()} nodos, {mesh.getNoE()} triángulos", flush=True)

# ----- modelo -----
model = Model(name='doble husillo', dim=2, mesh=mesh, mat=material('fundido', miu=MU, rho=0.0), psc=ff)
flow = model.physics
flow.addBC_NoSlipEdges(mesh.boundary_edges())
screws = [flow.addMovingBody(MovingBody(Shapes.booy_profile(FLIGHTS, C, R, (0.0, 0.0)),
                                        RigidMotion((0.0, 0.0), omega=OMEGA), name='izquierdo')),
          flow.addMovingBody(MovingBody(Shapes.booy_profile(FLIGHTS, C, R, (C, 0.0)),
                                        RigidMotion((C, 0.0), omega=OMEGA, angle0=Shapes.twin_screw_offset(FLIGHTS)), name='derecho'))]
model.solverConfiguration(Study=StudyType.steady_state, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)

period = 2.0 * np.pi / FLIGHTS / OMEGA                       # medio giro
times = np.linspace(0.0, period, N_ANGLES)
start = time.perf_counter()
sweep = quasi_steady_sweep(model, times,
                           on_step=lambda k, t, m: print(f"  ángulo {np.degrees(OMEGA * t):6.1f}°", flush=True) and False)
print(f"Barrido: {time.perf_counter() - start:.0f} s", flush=True)

torques = np.array([[load['torque'] for load in loads] for loads in sweep['loads']])     # par del fluido sobre cada husillo [N m / m]
power = -(torques.sum(axis=1)) * OMEGA                                                     # potencia por unidad de longitud [W/m]
print("Par medio por husillo [N m/m]:", ", ".join(f"{s.name} {T:.2f}" for s, T in zip(screws, torques.mean(axis=0))))
print(f"Potencia media por metro de husillo: {power.mean() / 1e3:.2f} kW/m")

# ----- figura -----
xy = np.array(mesh.coords[:, :2]) * 1e3
tri = mesh.triangulation(scale=1e3) if hasattr(mesh, 'triangulation') else None
picks = np.linspace(0, len(times) - 1, 4).round().astype(int)
fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
U = sweep['fields']['u']
speed_max = np.abs(U).max()
for ax, k in zip(axes.ravel()[:4], picks):
    u = U[k].reshape(-1, 2)
    speed = np.hypot(u[:, 0], u[:, 1])
    cs = ax.tricontourf(tri, speed, levels=np.linspace(0.0, OMEGA * RB, 21), cmap='viridis', extend='max')
    for s in screws:
        chi = s.nodal_fraction(mesh, times[k])
        ax.tricontour(tri, chi, levels=[0.5], colors='w', linewidths=1.0)
    step = max(1, len(xy) // 900)
    ax.quiver(xy[::step, 0], xy[::step, 1], u[::step, 0], u[::step, 1], color='k', width=0.002, scale=OMEGA * RB * 25)
    ax.set_aspect('equal')
    ax.set_title(f'{np.degrees(OMEGA * times[k]):.0f}°')
    ax.set_xlabel('x [mm]')
fig.colorbar(cs, ax=axes.ravel()[:4].tolist(), label='|u| [m/s]', shrink=0.8)
ax = axes.ravel()[4]
for s, T in zip(screws, torques.T):
    ax.plot(np.degrees(OMEGA * times), T, 'o-', label=s.name)
ax.set_xlabel('ángulo [°]'); ax.set_ylabel('par del fluido [N m / m]'); ax.grid(True); ax.legend()
ax.set_title('Par sobre cada husillo')
ax = axes.ravel()[5]
ax.plot(np.degrees(OMEGA * times), power / 1e3, 'o-')
ax.set_xlabel('ángulo [°]'); ax.set_ylabel('potencia [kW / m]'); ax.grid(True)
ax.set_title(f'Potencia, {RPM:.0f} rpm, μ = {MU:.0f} Pa s')
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados_vtk', 'doble_husillo_2d.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=110)
print("Figura:", os.path.abspath(out))
if 'Agg' not in plt.get_backend():
    plt.show()
