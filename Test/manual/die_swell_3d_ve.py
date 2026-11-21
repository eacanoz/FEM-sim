"""Viscoelastic (Giesekus) swell of a round die in 3D, quarter domain, with FreeSurface3D: Wi = lam U / R is raised by continuation, reusing the
surface of the previous step, as in Test/manual/die_swell_ve.py (2D). The round die can be compared with the axisymmetric 2D run of the code.

The memory of a process grows with the iterations of the surface (about 27 iterations of 90 k unknowns exhausted 31 GB), so a long sweep is
split in processes: --save-dir keeps the mesh and the fields after every converged Wi, and --load continues from one of those files (the Wi
of the file is --wi-start). For example

    python -u Test/manual/die_swell_3d_ve.py --wi-max 0.25 --save-dir estados            # 0.01 -> 0.25, writes estados/wi_0.25.npz
    python -u Test/manual/die_swell_3d_ve.py --wi-start 0.25 --wi-max 0.5 --load estados/wi_0.25.npz --save-dir estados
"""

import argparse
import logging
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from Source.Pre_processing.ExtrudedDie import extruded_die_mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.Viscoelastic import ve
from Source.Physics.FreeSurface3D import FreeSurface3D
from Source.enums import StudyType, ProblemType
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)

parser = argparse.ArgumentParser()
parser.add_argument('--n', type=int, default=2, help='elementos por lado de la seccion (2 es una malla gruesa)')
parser.add_argument('--wi-max', type=float, default=0.5)
parser.add_argument('--step', type=float, default=0.25)
parser.add_argument('--wi-start', type=float, default=0.01, help='Wi inicial (el del archivo de --load)')
parser.add_argument('--load', default=None, help='archivo .npz de un Wi ya convergido: continua desde el')
parser.add_argument('--save-dir', default=None, help='carpeta donde guardar el estado de cada Wi convergido')
args = parser.parse_args()

R, U = 1.0, 1.0
ALPHA, BETA = 0.2, 1.0 / 9.0
SIZES = dict(n=args.n, n_up=4, n_down=8, L1=2.0, L2=5.0)


def conditions(mesh, flow):
    profile = lambda x, y, z: (2.0 * U * (1.0 - (y * y + z * z) / R ** 2), 0.0, 0.0)
    flow.addBC_VelocityEdges(mesh.boundary_faces('inlet'), profile)
    flow.addBC_NoSlipEdges(mesh.boundary_faces('wall'))
    flow.addBC_SymmetryEdges(mesh.boundary_faces('sym_y'))
    flow.addBC_SymmetryEdges(mesh.boundary_faces('sym_z'))
    flow.addBC_OutletEdges(mesh.boundary_faces('outlet'), 0.0)


def fields_of(model):
    return {f'{part}|{name}': field for part, p in model.physics.parts.items() for name, field in p.var.items()}


def save_state(model, surface, path):
    data = {'xyz': surface._xyz()}
    data.update({key: np.asarray(field.values) for key, field in fields_of(model).items()})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **data)


def load_state(model, path):
    data = np.load(path)
    model.moveNodes(data['xyz'])                       # the surface was built on the straight mesh: its reference
    for key, field in fields_of(model).items():
        field.values = np.array(data[key])


mesh = extruded_die_mesh('circle', R, **SIZES)
faces = mesh.boundary_faces('surface')

# ----- newtoniano -----
model = Model(name='swell3d', dim=3, mesh=mesh, mat=material('X', miu=1.0, rho=1.0), psc=ff)
conditions(mesh, model.physics)
model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear)
print(f"Newtoniano: {mesh.getNoN()} nodos, {model.layout.ndof} incognitas", flush=True)
start = time.perf_counter()
surface = FreeSurface3D(model, faces, lip=0.0)
surface.solve(max_iterations=30, tol=1e-4, progress=False)
B_newtonian = surface.extents()[0]
print(f"Newtoniano: B = {B_newtonian:.4f} (raiz del area {surface.swell() ** 0.5:.4f}), {len(surface.history)} iteraciones, "
      f"{time.perf_counter() - start:.0f} s\n", flush=True)
del model, surface

# ----- Giesekus, con continuacion en Wi -----
mesh = extruded_die_mesh('circle', R, **SIZES)
faces = mesh.boundary_faces('surface')
wi = args.wi_start
model = Model(name='swell3d', dim=3, mesh=mesh, mat=material('X', miu=BETA, rho=1.0), psc=[ff, ve])
flow, polymer = model.physics.fluid, model.physics.viscoelastic
conditions(mesh, flow)
polymer.setModes([(1 - BETA, wi * R / U, ALPHA)])
polymer.setDEVSS(1 - BETA)
polymer.addBC_OutletEdges(mesh.boundary_faces('outlet'))


def inlet_gradient(x, y, z):
    g = np.zeros((3, 3))
    g[0, 1] = -4.0 * U * y / R ** 2
    g[0, 2] = -4.0 * U * z / R ** 2
    return g


polymer.addBC_InflowEdges(mesh.boundary_faces('inlet'), inlet_gradient)
model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method='auto')
print(f"Giesekus (alpha {ALPHA}, beta {BETA:.3f}): {model.layout.ndof} incognitas", flush=True)
surface = FreeSurface3D(model, faces, lip=0.0)
rows = []

if args.load:
    load_state(model, args.load)
    rows.append((wi, surface.extents()[0], surface.swell() ** 0.5))
    print(f"Estado de Wi = {wi:.2f} cargado de {args.load}: B = {rows[-1][1]:.4f} (raiz del area {rows[-1][2]:.4f})\n", flush=True)
    new = args.step if wi < 0.05 else wi + args.step
    polymer.setWeissenberg(new / wi)
    wi = new

while wi <= args.wi_max + 1e-9:
    print(f"Wi = {wi:.2f}", flush=True)
    start = time.perf_counter()
    if not surface.solve(max_iterations=30, tol=1e-4):
        print(f"Wi = {wi:.2f}: la superficie no converge", flush=True)
        break
    rows.append((wi, surface.extents()[0], surface.swell() ** 0.5))
    print(f"Wi = {wi:.2f}: B = {rows[-1][1]:.4f} (raiz del area {rows[-1][2]:.4f}) ({time.perf_counter() - start:.0f} s)\n", flush=True)
    if args.save_dir:
        save_state(model, surface, os.path.join(args.save_dir, f"wi_{wi:.2f}.npz"))
    surface.history = []
    new = args.step if wi < 0.05 else wi + args.step
    polymer.setWeissenberg(new / wi)
    wi = new

print(f"Newtoniano {B_newtonian:.4f}")
print("Wi, B, raiz del area:", ", ".join(f"{w:.2f} {b:.4f} {a:.4f}" for w, b, a in rows))
