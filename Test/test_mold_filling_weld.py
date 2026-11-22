"""Stage M4 of the multiphase plan (docs/PLAN_MULTIFASE.md), weld line: a plate 2 x 1 with a circular hole (an island) filled from one end. The melt splits around
the hole and the two branches meet behind it (the weld line, on the axis); the air that is left in the wake between the hole and the meeting point has no way out
(the only vent is the far end), so it stays: an air trap. Triangles from gmsh (unstructured), Newtonian melt.

Checked without a reference of the literature, by what the geometry imposes: the plate is symmetric about its axis, so the melt splits in two equal flows around the
hole, the front is symmetric, the branches meet on the axis behind the hole and the air of the wake is trapped; and the volume follows what enters.

Run from the project root:  python Test/test_mold_filling_weld.py
"""

import os
import sys
import traceback

import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.tri as mtri
import gmsh

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.LevelSet import LevelSet
from Source.Physics.MoldFilling import Phase, MeltAirViscosity, MoldFilling
from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers

L, H, XC, YC, R, U, MU = 2.0, 1.0, 0.8, 0.5, 0.2, 1.0, 2.0


def plate_with_hole(size):

    """The plate 2 x 1 minus a disk of radius 0.2 at (0.8, 0.5), triangles of about `size`, with the groups gate (x = 0), vent (x = 2), walls and hole."""

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add('plate')
        occ = gmsh.model.occ
        box = occ.addRectangle(0, 0, 0, L, H)
        disk = occ.addDisk(XC, YC, 0, R, R)
        fluid, _ = occ.cut([(2, box)], [(2, disk)])
        occ.synchronize()
        groups = {'gate': [], 'vent': [], 'walls': [], 'hole': []}
        for _, tag in gmsh.model.getBoundary(fluid, oriented=False):
            x, y, _ = occ.getCenterOfMass(1, tag)
            if abs(x) < 1e-9:
                groups['gate'].append(tag)
            elif abs(x - L) < 1e-9:
                groups['vent'].append(tag)
            elif abs(y) < 1e-9 or abs(y - H) < 1e-9:
                groups['walls'].append(tag)
            else:
                groups['hole'].append(tag)
        for name, tags in groups.items():
            gmsh.model.addPhysicalGroup(1, tags, name=name)
        gmsh.option.setNumber('Mesh.MeshSizeMax', size)
        gmsh.option.setNumber('Mesh.MeshSizeMin', size / 2)
        gmsh.model.mesh.generate(2)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()


def fill_plate(size=0.06, fraction=0.82):

    """Fills the plate until the melt is `fraction` of the volume of the plate. Returns (filling, mesh, area)."""

    mesh = plate_with_hole(size)
    model = Model(name='plate', dim=2, mesh=mesh, mat=material('X', miu=MU), psc=[ff, Phase])
    flow = model.physics.fluid
    gate = mesh.boundary_edges('gate')
    walls = list(mesh.boundary_edges('walls')) + list(mesh.boundary_edges('hole'))
    flow.addBC_VelocityEdges(gate, lambda x, y: (6 * U * y * (H - y) / H ** 2, 0.0))
    flow.addBC_OutletEdges(mesh.boundary_edges('vent'), 0.0, fully_developed=False)
    flow.addBC_NoSlipEdges(walls)
    flow.setViscosityLaw(MeltAirViscosity(MU, 1e-3), temperature='phi')
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    ls = LevelSet(mesh)
    ls.set_signed_distance(lambda x, y: 0.1 - x)
    filling = MoldFilling(model, ls, gate, wall_edges=walls)
    area = L * H - np.pi * R ** 2
    filling.v0 = ls.volume()
    while ls.volume() < fraction * area and len(filling.history) < 2000:
        filling.step()
    return filling, mesh, area


def test_the_melt_splits_in_two_and_meets_behind_the_hole():

    filling, mesh, area = fill_plate()
    ls = filling.ls
    xy = ls.disc.node_xy
    triangulation = mtri.Triangulation(xy[:, 0], xy[:, 1], ls.disc.conn[:, :3])
    u, p = filling.solve_flow()
    ux = mtri.LinearTriInterpolator(triangulation, u[:, 0])
    phi = mtri.LinearTriInterpolator(triangulation, np.clip(ls.phi, 0.0, 1.0))
    mirror = lambda field, x, y: (field(x, y), field(x, H - y))

    # 1. the flow rate that passes over the hole (x = XC, from its top to the wall) is half of what enters, and the same under it
    y_top = np.linspace(YC + R + 1e-6, H - 1e-6, 400)
    y_bottom = np.linspace(1e-6, YC - R - 1e-6, 400)
    over = np.trapezoid(np.ma.filled(ux(np.full_like(y_top, XC), y_top), 0.0), y_top)
    under = np.trapezoid(np.ma.filled(ux(np.full_like(y_bottom, XC), y_bottom), 0.0), y_bottom)
    q = filling.history[-1]['flow_in']
    # 2. the front is symmetric about the axis (the mesh is not: it is unstructured)
    pts = np.array([(x, y) for x in np.linspace(0.05, L - 0.05, 60) for y in np.linspace(0.05, 0.45, 12)])
    a, b = mirror(phi, pts[:, 0], pts[:, 1])
    ok = ~(np.ma.getmaskarray(a) | np.ma.getmaskarray(b))
    asymmetry = np.abs(np.ma.filled(a, 0.0)[ok] - np.ma.filled(b, 0.0)[ok])
    # 3. behind the hole: the air of the wake is trapped (phi < 1/2 on the axis just behind it), the branches have met further down (phi > 1/2 on the axis)
    trap = float(phi(XC + R + 0.04, YC))
    weld = float(phi(XC + R + 0.6, YC))
    # 4. the volume follows what enters
    h = filling.history
    t = np.array([e['t'] for e in h])
    entered = float(np.sum(np.array([e['flow_in'] for e in h]) * np.diff(np.r_[0.0, t])))
    mass = abs(h[-1]['volume'] - filling.v0 - entered)
    print(f"   {mesh.getNoN()} nodes, {len(h)} steps; flow over the hole {over / q:.3f} of Q, under it {under / q:.3f} (0.5 each); front asymmetry: mean {asymmetry.mean():.4f}, "
          f"max {asymmetry.max():.2f}; phi behind the hole {trap:.2f} (air trap), further down on the axis {weld:.2f} (weld); mass {mass / area:.1e}")
    assert abs(over / q - 0.5) < 0.03 and abs(under / q - 0.5) < 0.03
    assert asymmetry.mean() < 0.02
    assert trap < 0.5 and weld > 0.5
    assert mass < 5e-3 * area


if __name__ == "__main__":
    tests = [test_the_melt_splits_in_two_and_meets_behind_the_hole]
    failed = 0
    for t in tests:
        try:
            t()
            print("PASS ", t.__name__, flush=True)
        except Exception as e:
            traceback.print_exc()
            failed += 1
            print("FAIL ", t.__name__, repr(e), flush=True)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
