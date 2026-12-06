## Ejemplo: mezcla distributiva en la sección de una extrusora de doble husillo corrotante (Source/Post_processing/Mixing.py)
#
# La misma sección que Example_Twin_Screw_2D.py: dos husillos bilobulares autolimpiantes (perfil de Booy) en un barril en ocho, masa
# fundida newtoniana y reptante. Un barrido cuasi-estacionario en medio giro (el período del perfil) da la velocidad en cada ángulo; entre
# ángulos se interpola en el tiempo y el barrido se repite cada medio giro.
#
# Se siembran partículas en todo el fluido, de dos colores según el lado del barril (x < C/2 rojo, x > C/2 azul), y se llevan durante
# varias vueltas. Resultado: las partículas tras 0, 1, 3 y N vueltas; el índice de mezcla por entropía (0 separados, 1 mezclados) y la
# intensidad de segregación frente a las vueltas; la distribución del estiramiento de líneas materiales (ln λ) y el mapa del parámetro de
# tipo de flujo λ_MZ (0 rotación, 0.5 cizalla, 1 elongación) en un ángulo. Las partículas quedan para ParaView en
# resultados_vtk/mezcla_doble_husillo.pvd.
#
# Parámetros: python Example_Twin_Screw_Mixing_2D.py [vueltas, 6 por defecto] [partículas, 3000] [ángulos por medio giro, 24]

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
from Source.Post_processing import Mixing
from Source.enums import StudyType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)

TURNS = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
N_PARTICLES = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
N_ANGLES = int(sys.argv[3]) if len(sys.argv) > 3 else 24

R, C, RB = 19e-3, 32e-3, 20e-3   # cresta, distancia entre ejes, barril [m]
FLIGHTS = 2
RPM = 100.0
OMEGA = 2.0 * np.pi * RPM / 60.0
MU = 1000.0
SIZE = 0.6e-3

# ----- barril en ocho y modelo -----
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

model = Model(name='doble husillo', dim=2, mesh=mesh, mat=material('fundido', miu=MU, rho=0.0), psc=ff)
flow = model.physics
flow.addBC_NoSlipEdges(mesh.boundary_edges())
flow.addMovingBody(MovingBody(Shapes.booy_profile(FLIGHTS, C, R, (0.0, 0.0)), RigidMotion((0.0, 0.0), omega=OMEGA), name='izquierdo'))
flow.addMovingBody(MovingBody(Shapes.booy_profile(FLIGHTS, C, R, (C, 0.0)),
                              RigidMotion((C, 0.0), omega=OMEGA, angle0=Shapes.twin_screw_offset(FLIGHTS)), name='derecho'))
model.solverConfiguration(Study=StudyType.steady_state, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)

# ----- velocidad en medio giro -----
period = 2.0 * np.pi / FLIGHTS / OMEGA
turn = 2.0 * np.pi / OMEGA
start = time.perf_counter()
sweep = quasi_steady_sweep(model, np.linspace(0.0, period, N_ANGLES + 1)[:-1])
history = Mixing.FlowHistory.from_sweep(model, sweep, period=period)
print(f"Barrido de {N_ANGLES} ángulos: {time.perf_counter() - start:.0f} s", flush=True)

# ----- partículas -----
x0 = Mixing.seed_points(history, N_PARTICLES)
color = x0[:, 0] < 0.5 * C
bounds = (mesh.coords[:, :2].min(axis=0), mesh.coords[:, :2].max(axis=0))
cells = (24, 12)
mixing = []


def on_save(k, t, tracks):
    seg = Mixing.segregation(tracks.positions[k], color, cells=cells, bounds=bounds)
    mixing.append((t / turn, seg['entropy_index'], seg['intensity']))
    print(f"  vuelta {t / turn:5.2f}: índice de entropía {seg['entropy_index']:.3f}, intensidad {seg['intensity']:.3f}", flush=True)


start = time.perf_counter()
steps_per_turn = 360                                          # un grado por paso
saves_per_turn = 4
mixing.append((0.0, *[Mixing.segregation(x0, color, cells=cells, bounds=bounds)[k] for k in ('entropy_index', 'intensity')]))
tracks = Mixing.track(history, x0, t_end=TURNS * turn, dt=turn / steps_per_turn, save_every=steps_per_turn // saves_per_turn,
                      on_save=on_save)
print(f"Trazado de {N_PARTICLES} partículas en {TURNS:g} vueltas: {time.perf_counter() - start:.0f} s", flush=True)
print(f"Salieron del barril: {tracks.exited.mean():.2%}; devueltas fuera de un husillo: {tracks.pushes.mean():.1f} veces por partícula")
print(f"ln λ medio al final: {np.nanmean(tracks.log_stretch[-1]):.2f}; tipo de flujo medio: {np.nanmean(tracks.flow_type):.2f}; "
      f"deformación acumulada media: {np.nanmean(tracks.strain[-1]):.0f}")

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados_vtk')
pvd = tracks.to_vtk(os.path.join(out_dir, 'mezcla_doble_husillo'), labels=color)

# ----- figura -----
fig, axes = plt.subplots(2, 4, figsize=(18, 8), constrained_layout=True)
tri = mesh.triangulation(scale=1e3)
turns_saved = tracks.times / turn
picks = [int(np.argmin(np.abs(turns_saved - v))) for v in (0.0, 1.0, min(3.0, TURNS), TURNS)]
for ax, k in zip(axes[0], picks):
    x = tracks.positions[k] * 1e3
    ax.triplot(tri, color='0.92', linewidth=0.3)
    for body in history.bodies:
        ax.tricontourf(tri, body.nodal_fraction(mesh, tracks.times[k]), levels=[0.5, 1.5], colors='0.6')
    ax.scatter(x[color, 0], x[color, 1], s=1.5, c='tab:red', linewidths=0)
    ax.scatter(x[~color, 0], x[~color, 1], s=1.5, c='tab:blue', linewidths=0)
    ax.set_aspect('equal')
    ax.set_title(f'{turns_saved[k]:.0f} vuelta' + ('' if round(turns_saved[k]) == 1 else 's'))
    ax.set_xlabel('x [mm]')

m = np.array(mixing)
ax = axes[1, 0]
ax.plot(m[:, 0], m[:, 1], 'o-', label='índice de entropía')
ax.plot(m[:, 0], m[:, 2], 's-', label='intensidad de segregación')
ax.set_xlabel('vueltas'); ax.set_ylim(0, 1.05); ax.grid(True); ax.legend()
ax.set_title(f'Mezcla en una rejilla de {cells[0]} x {cells[1]} celdas')

ax = axes[1, 1]
for k in picks[1:]:
    ax.hist(tracks.log_stretch[k][np.isfinite(tracks.log_stretch[k])], bins=50, histtype='step', density=True,
            label=f'{turns_saved[k]:.0f} vuelta' + ('' if round(turns_saved[k]) == 1 else 's'))
ax.set_xlabel('ln λ (estiramiento de líneas materiales)'); ax.set_ylabel('densidad'); ax.legend(); ax.grid(True)
ax.set_title('Distribución del estiramiento')

ax = axes[1, 2]
u_mid = sweep['fields']['u'][N_ANGLES // 4]
lam = Mixing.flow_type(mesh, u_mid)
inside = np.zeros(len(lam), dtype=bool)
for body in history.bodies:
    inside |= body.nodal_fraction(mesh, sweep['times'][N_ANGLES // 4]) > 0.5
lam[inside] = np.nan
cs = ax.tricontourf(tri, np.nan_to_num(lam, nan=-1), levels=np.linspace(0, 1, 11), cmap='coolwarm')
ax.set_aspect('equal'); ax.set_xlabel('x [mm]')
fig.colorbar(cs, ax=ax, label='λ_MZ', shrink=0.8)
ax.set_title(f'Tipo de flujo a {np.degrees(OMEGA * sweep["times"][N_ANGLES // 4]):.0f}°')

ax = axes[1, 3]
ax.hist(tracks.flow_type[np.isfinite(tracks.flow_type)], bins=40, range=(0, 1), density=True)
ax.set_xlabel('λ_MZ medio en la trayectoria'); ax.set_ylabel('densidad'); ax.grid(True)
ax.set_title('Tipo de flujo que ve cada partícula')

out = os.path.join(out_dir, 'mezcla_doble_husillo.png')
fig.savefig(out, dpi=110)
print("Figura:", os.path.abspath(out))
print("Partículas para ParaView:", os.path.abspath(pvd))
if 'Agg' not in plt.get_backend():
    plt.show()
