"""Manual check of the thermal filling in 3D (stage M6 of docs/PLAN_MULTIFASE.md): a slab with symmetry planes is the 2D slit of
Test/test_mold_filling_thermal.py extruded, so the pressure gradient of the cooling melt at 5-8 mm must be the 2D one (-72.1 MPa/m with 12 elements across the
gap, front at 11 mm; Hele-Shaw -70.2). It takes minutes: not in run_tests.py.

Run from the project root:  python -u Test/manual/mold_filling_3d_thermal.py
"""

import os
import sys
import time

import numpy as np
import jax.numpy as jnp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.HeatTransfer import ht
from Source.Physics.LevelSet import LevelSet
from Source.Physics.MoldFilling import Phase, MeltAirViscosity, MoldFilling
from Source.enums import ElementType, StudyType, SolverType, DirectSolvers
from test_mold_filling_thermal import LAW, H, U, RHO, CP, K, K_AIR, MU0_230

L, W, ny, nz = 0.014, 0.0005, 12, 2
nx = 10 * ny
mesh = Mesh()
mesh.generate3DMesh((L, H, W), (nx, ny, nz), ElementType.hexahedron, order=1)
model = Model(name='thermal_slab', dim=3, mesh=mesh, mat=material('X', miu=1.0, rho=RHO, Cp=CP, k=K), psc=[ff, ht, Phase])
flow, heat = model.physics.fluid, model.physics.heat
flow.viscous_projection = False
inlet = mesh.boundary_faces(lambda x, y, z: x < 1e-12)
walls = mesh.boundary_faces(lambda x, y, z: y < 1e-12 or y > H - 1e-12)
flow.addBC_VelocityEdges(inlet, lambda x, y, z: (6 * U * y * (H - y) / H ** 2, 0.0, 0.0))
flow.addBC_OutletEdges(mesh.boundary_faces(lambda x, y, z: x > L - 1e-12), 0.0, fully_developed=False)
flow.addBC_NoSlipEdges(walls)
flow.addBC_SymmetryEdges(mesh.boundary_faces(lambda x, y, z: z < 1e-12 or z > W - 1e-12))
flow.setViscosityLaw(MeltAirViscosity(LAW, 1e-3, reference=MU0_230), fields=('T', 'phi'))
flow.setViscousHeating(True)
model.physics.setVelocity('u')
model.physics.setStabilization('SUPG')
heat.setConductivityLaw(lambda T, phi: K_AIR + (K - K_AIR) * jnp.clip((phi - 0.5) * 3.0 + 0.5, 0.0, 1.0), depends_on=('T', 'phi'))
heat.addBC_TemperatureEdges(inlet, 230.0)
heat.addBC_TemperatureEdges(walls, 50.0)
model.physics.initField('T', 230.0)
model.solverConfiguration(Study=StudyType.transient, Type=None, Method=SolverType.direct, Solver=DirectSolvers.PARDISO, timeDisc=1.0, timeStep=1e-3, totalTime=1e-3)
ls = LevelSet(mesh)
ls.set_signed_distance(lambda x, y, z: 3 * L / nx - x)
filling = MoldFilling(model, ls, inlet, wall_edges=walls, speed=1.5 * U)
xyz = ls.disc.node_xy
inside = (xyz[:, 1] > 1e-12) & (xyz[:, 1] < H - 1e-12)
columns = np.unique(np.round(xyz[inside, 0], 12))


def front():
    mean = np.array([ls.phi[inside & (np.abs(xyz[:, 0] - x) < 1e-12)].mean() for x in columns])
    k = np.flatnonzero(mean < 0.5)
    return columns[k[0] - 1] + (mean[k[0] - 1] - 0.5) / (mean[k[0] - 1] - mean[k[0]]) * (columns[k[0]] - columns[k[0] - 1]) if len(k) else 0.0


start = time.perf_counter()
steps = 0
while front() < 0.011:
    filling.step()
    steps += 1
    if steps % 20 == 0:
        print(f"   step {steps}, front {front() * 1e3:.2f} mm, {time.perf_counter() - start:.0f} s", flush=True)
state = model.layout.split(np.array(model._state()))
p = np.array(state['p'])
cols = np.unique(np.round(xyz[:, 0], 12))
mean = np.array([p[np.abs(xyz[:, 0] - x) < 1e-12].mean() for x in cols])
g = (np.interp(0.008, cols, mean) - np.interp(0.005, cols, mean)) / 0.003
print(f"3D slab: dp/dx {g / 1e6:.2f} MPa/m (2D: -72.1, Hele-Shaw -70.2); T in [{np.array(state['T']).min():.1f}, {np.array(state['T']).max():.1f}]; "
      f"{steps} steps, {time.perf_counter() - start:.0f} s")
