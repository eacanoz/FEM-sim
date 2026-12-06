## Ejemplo: temperatura en la sección de una extrusora de doble husillo corrotante (calor con piezas móviles, Source/Physics/MovingBody.py)
#
# La misma sección que Example_Twin_Screw_2D.py: dos husillos bilobulares autolimpiantes (perfil de Booy) que giran dentro de un barril en
# ocho, con masa fundida newtoniana y reptante. Se resuelven juntos el flujo y el calor (Model(psc=[ff, ht])):
#   * la disipación viscosa calienta la masa, sobre todo en las holguras entre cresta y barril y en el engrane;
#   * los husillos son de acero en la ecuación de calor (ht.addSolidBody): conducen, guardan calor y lo llevan al girar;
#   * el barril está a 220 °C.
# El calor necesita segundos para cruzar una holgura de masa y decenas de segundos para cruzar el acero, y un giro dura una fracción de
# segundo: la temperatura apenas cambia dentro de un período y ve las medias de un barrido cuasi-estacionario (MovingBody.PeriodAverage):
# la velocidad media, la disipación media y la fracción de tiempo que cada punto está dentro de un husillo.
# Dos casos: husillos sin atemperar (todo el calor sale por el barril) y husillos atemperados con un núcleo a 200 °C (un canal de aceite
# en el eje).
#
# En 2D no hay flujo axial: la masa no se renueva y el estado estacionario es el de una sección cerrada (como una cámara de mezcla con el
# barril refrigerado). Sirve para ver dónde se genera el calor y cuánto sube la temperatura en las holguras.
#
# Resultado: el mapa de temperatura de los dos casos, la temperatura a lo largo del eje de los husillos y el balance de energía: la
# potencia media de los husillos frente al calor que sale por el barril y por los núcleos.
#
# Malla cuadrática (Taylor-Hood): la velocidad no tiene término PSPG y la potencia del par es exactamente la disipación (viscosa más la de
# la penalización). Con elementos lineales el PSPG deja que el flujo se comprima un poco dentro de los husillos y la potencia del par incluye
# un trabajo de la presión que no calienta (un tercio de ella en esta sección).
#
# La potencia converge con la malla en primer orden (la penalización desplaza la pared una fracción de elemento, y las holguras miden 1 mm):
# con 0.30, 0.20 y 0.14 mm en las holguras da 9024, 9223 y 9358 W/m a 60 rpm (6 ángulos). En un ángulo, frente a una malla ajustada a los
# husillos, queda un 9, 5.5 y 4 % por debajo: con la malla por defecto el calentamiento es un 9 % bajo. El balance de calor sí es exacto
# respecto de la potencia calculada. Con la malla por defecto: 8.6 kW/m de media, 378 °C sin atemperar y 230 °C con los núcleos a 200 °C.
#
# Parámetros: python Example_Twin_Screw_Heat_2D.py [rpm, 60 por defecto] [ángulos por medio giro, 12] [tamaño en las holguras en mm, 0.3]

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
from Source.Physics.HeatTransfer import ht
from Source.Physics.MovingBody import MovingBody, RigidMotion, PeriodAverage, quasi_steady_sweep, body_temperature
from Source.enums import StudyType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)

RPM = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
N_ANGLES = int(sys.argv[2]) if len(sys.argv) > 2 else 12

R, C, RB = 19e-3, 32e-3, 20e-3          # cresta, distancia entre ejes, barril [m]
FLIGHTS = 2
OMEGA = 2.0 * np.pi * RPM / 60.0
MU, K, RHO, CP = 1000.0, 0.2, 900.0, 2000.0   # masa fundida: viscosidad [Pa s], conductividad [W/(m K)], densidad, calor específico
K_STEEL, RHOCP_STEEL = 40.0, 3.8e6             # acero
T_BARREL, T_CORE, R_CORE = 220.0, 200.0, 5e-3  # barril, núcleo atemperado de los husillos y su radio
CLEARANCE = 1e-3                               # holgura entre husillos (la de cresta y barril es RB - R = 1 mm)
SIZE = 1.0e-3                                  # malla cuadrática (Taylor-Hood): ver la nota del balance
FINE = (float(sys.argv[3]) if len(sys.argv) > 3 else 0.3) * 1e-3   # tamaño en las holguras

# ----- barril en ocho, con la malla fina junto al barril (holgura cresta-barril) y en el engrane -----
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
try:
    occ = gmsh.model.occ
    occ.fuse([(2, occ.addDisk(0, 0, 0, RB, RB))], [(2, occ.addDisk(C, 0, 0, RB, RB))])
    occ.synchronize()
    field = gmsh.model.mesh.field
    distance = field.add("Distance")
    field.setNumbers(distance, "CurvesList", [c[1] for c in gmsh.model.getEntities(1)])
    field.setNumber(distance, "Sampling", 400)
    near_wall = field.add("Threshold")
    field.setNumber(near_wall, "InField", distance)
    for name, value in (("SizeMin", FINE), ("SizeMax", SIZE), ("DistMin", 1.2e-3), ("DistMax", 4e-3)):
        field.setNumber(near_wall, name, value)
    intermesh = field.add("Ball")
    for name, value in (("XCenter", C / 2), ("YCenter", 0.0), ("Radius", 7e-3), ("Thickness", 3e-3), ("VIn", FINE), ("VOut", SIZE)):
        field.setNumber(intermesh, name, value)
    both = field.add("Min")
    field.setNumbers(both, "FieldsList", [near_wall, intermesh])
    field.setAsBackgroundMesh(both)
    for option in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(option, 0)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(2)
    mesh = Mesh.from_gmsh_model()
finally:
    gmsh.finalize()
print(f"Malla: {len(mesh.coords)} nodos (Taylor-Hood), {FINE * 1e3:.2f} mm en las holguras")
wall = mesh.boundary_edges()
period = 2.0 * np.pi / FLIGHTS / OMEGA
screws = [MovingBody(Shapes.booy_profile(FLIGHTS, C, R, (0.0, 0.0), clearance=CLEARANCE), RigidMotion((0.0, 0.0), omega=OMEGA), name='izquierdo'),
          MovingBody(Shapes.booy_profile(FLIGHTS, C, R, (C, 0.0), clearance=CLEARANCE),
                     RigidMotion((C, 0.0), omega=OMEGA, angle0=Shapes.twin_screw_offset(FLIGHTS)), name='derecho')]

# ----- flujo en medio giro y sus medias -----
flow_model = Model(name='doble husillo', dim=2, mesh=mesh, mat=material('fundido', miu=MU), psc=ff)
flow_model.physics.addBC_NoSlipEdges(wall)
for screw in screws:
    flow_model.physics.addMovingBody(screw)
flow_model.solverConfiguration(Study=StudyType.steady_state, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
start = time.perf_counter()
sweep = quasi_steady_sweep(flow_model, np.linspace(0.0, period, N_ANGLES + 1)[:-1])
average = PeriodAverage(flow_model, sweep, period)
print(f"Barrido de {N_ANGLES} ángulos y medias del período: {time.perf_counter() - start:.0f} s")
print(f"Potencia de los husillos: media {average.power:.0f} W/m, entre {average.power_per_time.min():.0f} y "
      f"{average.power_per_time.max():.0f} W/m según el ángulo")


def heat_case(tempered):

    """Calor con las medias del período; tempered: núcleo de cada husillo a T_CORE."""

    model = Model(name='calor', dim=2, mesh=mesh, mat=material('fundido', rho=RHO, Cp=CP, k=K), psc=ht)
    heat = model.physics
    heat.setPeriodAverage(average)
    heat.setStabilization('SUPG')
    heat.addBC_TemperatureEdges(wall, T_BARREL)
    solids = [heat.addSolidBody(screw, k=K_STEEL, rho_cp=RHOCP_STEEL, temperature=T_CORE if tempered else None,
                                core=Shapes.circle(R_CORE, tuple(screw.motion.center)) if tempered else None) for screw in screws]
    model.solverConfiguration(Study=StudyType.steady_state, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    model.solve()
    temps = [body_temperature(model, s) for s in solids]
    T = np.array(heat.var['T'].values)
    record = {'barrel': -heat.boundaryFlux(wall), 'cores': sum(t['heat'] for t in temps), 'T': T, 'screws': temps}
    print(f"Husillos {'atemperados' if tempered else 'sin atemperar'}: T máx {T.max():.1f} °C; husillos "
          f"{temps[0]['mean']:.1f} / {temps[1]['mean']:.1f} °C de media; sale por el barril {record['barrel']:.0f} W/m y por los núcleos "
          f"{record['cores']:.0f} W/m (potencia {average.power:.0f} W/m)")
    return record


cases = {'sin atemperar': heat_case(False), 'atemperados': heat_case(True)}

# ----- figura -----
fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
tri = mesh.triangulation(scale=1e3)
xy = np.array(mesh.coords[:, :2])
for ax, (label, case) in zip(axes[0], cases.items()):
    cs = ax.tricontourf(tri, case['T'], levels=np.linspace(case['T'].min() - 0.5, case['T'].max() + 0.5, 25), cmap='inferno')
    for screw in screws:
        ax.tricontour(tri, screw.nodal_fraction(mesh, 0.0), levels=[0.5], colors='w', linewidths=0.6, linestyles='--')
        ax.add_patch(plt.Circle(screw.motion.center * 1e3, (C - CLEARANCE - R) * 1e3, fill=False, color='w', lw=0.6))
    ax.set_aspect('equal')
    ax.set_xlabel('x [mm]')
    ax.set_title(f'Husillos {label}: T máx {case["T"].max():.1f} °C')
    fig.colorbar(cs, ax=ax, label='T media en el período [°C]', shrink=0.8)

ax = axes[1, 0]
line = np.abs(xy[:, 1]) < 0.4 * SIZE
order = np.argsort(xy[line, 0])
for label, case in cases.items():
    ax.plot(xy[line, 0][order] * 1e3, case['T'][line][order], '.-', ms=2, label=f'husillos {label}')
ax.axhline(T_BARREL, color='0.5', ls=':', label='barril')
ax.set_xlabel('x [mm] (eje que une los husillos)'); ax.set_ylabel('T [°C]'); ax.grid(True); ax.legend()
ax.set_title('Temperatura a lo largo de y = 0')

ax = axes[1, 1]
angles = np.degrees(OMEGA * sweep['times'])
ax.plot(angles, average.power_per_time, 'o-', label='potencia según el ángulo')
ax.axhline(average.power, color='k', label=f'media: {average.power:.0f} W/m')
for label, case in cases.items():
    ax.axhline(case['barrel'] + case['cores'], ls='--', color='tab:red' if 'sin' in label else 'tab:green',
               label=f'calor que sale, {label}: {case["barrel"] + case["cores"]:.0f} W/m')
ax.set_xlabel('ángulo [°]'); ax.set_ylabel('W por metro de husillo'); ax.grid(True); ax.legend(fontsize=8)
ax.set_title('Balance de energía: potencia media = calor que sale')

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados_vtk', 'calor_doble_husillo.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=110)
print("Figura:", os.path.abspath(out))
if 'Agg' not in plt.get_backend():
    plt.show()
