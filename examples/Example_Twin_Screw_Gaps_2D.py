## Ejemplo: holguras de las crestas en un doble husillo corrotante 2D (Source/Physics/Extruder.py: crest_gaps, fase D4)
#
# La misma sección que Example_Twin_Screw_2D.py (dos husillos bilobulares de Booy, autolimpiantes, en un barril en ocho, cuerpos
# superpuestos sobre una malla fija del barril), con la malla fina en las holguras de 1 mm entre las crestas y el barril y en la zona de
# engrane. En cada ángulo se mide, en cada cresta que mira al barril:
#   - el caudal que pasa por la holgura en el marco del husillo (el mismo por cada línea radial de la cresta: allí el flujo es estacionario);
#   - la diferencia de presión a través de la cresta (después menos antes, en el sentido de giro);
#   - el caudal que la lubricación (Reynolds) da para esa diferencia de presión en la misma holgura: si la holgura está resuelta coinciden.
# Las crestas que miran al otro husillo (en el engrane) no son una holgura con el barril y se marcan como tales.
#
# Parámetros: python Example_Twin_Screw_Gaps_2D.py [tamaño en las holguras en mm, 0.2] [número de ángulos, 7]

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
from Source.Physics.Extruder import crest_gaps
from Source.enums import StudyType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)

FINE = float(sys.argv[1]) * 1e-3 if len(sys.argv) > 1 else 0.2e-3
N_ANGLES = int(sys.argv[2]) if len(sys.argv) > 2 else 7

R = 19e-3                 # radio de la cresta [m]
C = 32e-3                 # distancia entre ejes [m]
RB = 20e-3                # radio del barril [m]: holgura de 1 mm en la cresta
FLIGHTS = 2
RPM = 100.0
OMEGA = 2.0 * np.pi * RPM / 60.0
MU = 1000.0               # [Pa s]

# ----- barril en ocho, fino junto a la pared y en el engrane -----
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
try:
    occ = gmsh.model.occ
    occ.fuse([(2, occ.addDisk(0, 0, 0, RB, RB))], [(2, occ.addDisk(C, 0, 0, RB, RB))])
    occ.synchronize()
    field = gmsh.model.mesh.field
    distance = field.add("Distance")
    field.setNumbers(distance, "CurvesList", [c[1] for c in gmsh.model.getEntities(1)])
    field.setNumber(distance, "Sampling", 1500)
    threshold = field.add("Threshold")
    field.setNumber(threshold, "InField", distance)
    for name, value in (("SizeMin", FINE), ("SizeMax", 1e-3), ("DistMin", 1.2e-3), ("DistMax", 4e-3)):
        field.setNumber(threshold, name, value)
    ball = field.add("Ball")
    for name, value in (("XCenter", C / 2), ("YCenter", 0.0), ("Radius", 7e-3), ("Thickness", 3e-3), ("VIn", FINE), ("VOut", 1e-3)):
        field.setNumber(ball, name, value)
    both = field.add("Min")
    field.setNumbers(both, "FieldsList", [threshold, ball])
    field.setAsBackgroundMesh(both)
    for option in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(option, 0)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(2)
    mesh = Mesh.from_gmsh_model()
finally:
    gmsh.finalize()
print(f"Malla: {mesh.getNoN()} nodos, {mesh.getNoE()} triángulos (Taylor-Hood)", flush=True)

# ----- modelo -----
model = Model(name='holguras doble husillo', dim=2, mesh=mesh, mat=material('fundido', miu=MU, rho=0.0), psc=ff)
flow = model.physics
flow.addBC_NoSlipEdges(mesh.boundary_edges())
centers = ((0.0, 0.0), (C, 0.0))
turns = (0.0, Shapes.twin_screw_offset(FLIGHTS))
screws = [flow.addMovingBody(MovingBody(Shapes.booy_profile(FLIGHTS, C, R, center), RigidMotion(center, omega=OMEGA, angle0=turn),
                                        name=name))
          for center, turn, name in zip(centers, turns, ('izquierdo', 'derecho'))]
model.solverConfiguration(Study=StudyType.steady_state, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)

rows = []


def measure(k, t, m):
    angle = np.degrees(OMEGA * t)
    for s in screws:
        for crest, g in enumerate(crest_gaps(m, s, FLIGHTS, C, R, RB, MU, t=t)):
            rows.append((angle, s.name, crest, g))
            where = f"{s.name:9s} cresta a {np.degrees(g['angle']) % 360:6.1f}°"
            if g['valid']:
                print(f"  {angle:5.1f}°  {where}: q {g['q'] * 1e6:7.2f} mm2/s, Δp {g['dp'] / 1e5:7.1f} bar, "
                      f"lubricación {g['q_lubrication'] * 1e6:7.2f} ({g['q_lubrication'] / g['q'] - 1:+.3f})", flush=True)
            else:
                print(f"  {angle:5.1f}°  {where}: en el engrane", flush=True)
    return False


period = 2.0 * np.pi / FLIGHTS / OMEGA
times = np.linspace(0.0, period, N_ANGLES)
start = time.perf_counter()
sweep = quasi_steady_sweep(model, times, on_step=measure)
print(f"Barrido: {time.perf_counter() - start:.0f} s", flush=True)
torques = np.array([[load['torque'] for load in loads] for loads in sweep['loads']])
power = -(torques.sum(axis=1)) * OMEGA
print(f"Potencia media por metro de husillo: {power.mean() / 1e3:.2f} kW/m")

# ----- figura: presión a través de cada cresta frente al ángulo de giro -----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
for name, marker in (('izquierdo', 'o'), ('derecho', 's')):
    for crest in range(FLIGHTS):
        pts = [(a, g) for a, n, c, g in rows if n == name and c == crest]           # en el engrane: hueco en la curva
        a = np.array([p[0] for p in pts])
        pick = lambda key: np.array([p[1][key] if p[1]['valid'] else np.nan for p in pts])
        ax1.plot(a, pick('dp') / 1e5, marker + '-', label=f'{name}, cresta {crest + 1}')
        ax2.plot(a, pick('q') * 1e6, marker + '-', label=f'{name}, cresta {crest + 1} (FEM)')
        ax2.plot(a, pick('q_lubrication') * 1e6, marker, mfc='none', color=ax2.lines[-1].get_color(),
                 label=f'{name}, cresta {crest + 1} (Reynolds)')
ax1.set_xlabel('ángulo de giro [°]'); ax1.set_ylabel('Δp a través de la cresta [bar]'); ax1.grid(True); ax1.legend(fontsize=8)
ax1.set_title(f'{RPM:.0f} rpm, μ = {MU:.0f} Pa s, holgura 1 mm')
ax2.set_xlabel('ángulo de giro [°]'); ax2.set_ylabel('caudal por la holgura [mm²/s]'); ax2.grid(True); ax2.legend(fontsize=7)
ax2.set_title('Caudal en el marco del husillo')
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados_vtk', 'doble_husillo_holguras.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=110)
print("Figura:", os.path.abspath(out))
if 'Agg' not in plt.get_backend():
    plt.show()
