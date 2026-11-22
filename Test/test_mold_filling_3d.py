"""Stage M6 of the multiphase plan (docs/PLAN_MULTIFASE.md): filling in 3D with hexahedra (hex8, equal order with PSPG). The slab with symmetry planes
is the 2D slit extruded, so it must give the 2D answer and no variation across the planes; the rectangular duct, filled with the exact profile of its
fully developed flow, must give the pressure gradient of the series solution (a flow that is 3D: the walls on four sides).

Run from the project root:  python Test/test_mold_filling_3d.py
"""

import os
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.LevelSet import LevelSet
from Source.Physics.MoldFilling import Phase, MeltAirViscosity, MoldFilling
from Source.enums import ElementType, StudyType, ProblemType, SolverType, DirectSolvers


def duct_series(y, z, a, b, G, mu, terms=60):

    """Fully developed flow in the rectangular duct 0 < y < a, 0 < z < b under the pressure gradient -G: the plane profile G y (a - y) / (2 mu) minus
    the harmonic series 4 G a^2 / (mu pi^3) sum over odd n of cosh(n pi (z - b/2) / a) / cosh(n pi b / (2a)) sin(n pi y / a) / n^3; and the flow rate
    Q = G a^3 b / (12 mu) [1 - 192 a / (pi^5 b) sum over odd n of tanh(n pi b / (2a)) / n^5]. (As in Test/test_3d_flow.py.)"""

    n = np.arange(1, 2 * terms, 2)
    y, z = np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    shape = np.cosh(np.multiply.outer(z - b / 2, n * np.pi / a)) / np.cosh(n * np.pi * b / (2 * a))
    u = G / (2 * mu) * y * (a - y) - 4 * G * a ** 2 / (mu * np.pi ** 3) * np.sum(shape * np.sin(np.multiply.outer(y, n * np.pi / a)) / n ** 3, axis=-1)
    Q = G * a ** 3 * b / (12 * mu) * (1 - 192 * a / (np.pi ** 5 * b) * np.sum(np.tanh(n * np.pi * b / (2 * a)) / n ** 5))
    return u, Q


def run_filling(mesh, inlet, walls, sides, profile, mu, x_end, cross, L, max_steps=600):

    """Fills the box until the mean front is at x_end. sides: the faces of symmetry (or None). cross(xyz) -> bool of the nodes inside the section (off the walls)."""

    model = Model(name='fill3d', dim=3, mesh=mesh, mat=material('X', miu=mu), psc=[ff, Phase])
    flow = model.physics.fluid
    flow.viscous_projection = False          # the recovered viscous stress of PSPG (patch fit) is not invariant across a few layers of elements in 3D
    flow.addBC_VelocityEdges(inlet, profile)
    flow.addBC_OutletEdges(mesh.boundary_faces(lambda x, y, z: x > L - 1e-9), 0.0, fully_developed=False)
    flow.addBC_NoSlipEdges(walls)
    if sides is not None:
        flow.addBC_SymmetryEdges(sides)
    flow.setViscosityLaw(MeltAirViscosity(mu, 1e-3), temperature='phi')
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    ls = LevelSet(mesh)
    nx = len(np.unique(np.round(ls.disc.node_xy[:, 0], 12))) - 1
    ls.set_signed_distance(lambda x, y, z: 3 * L / nx - x)
    filling = MoldFilling(model, ls, inlet, wall_edges=walls)
    filling.v0 = ls.volume()
    xyz = ls.disc.node_xy
    inside = cross(xyz)
    columns = np.unique(np.round(xyz[inside, 0], 12))

    def front():
        mean = np.array([ls.phi[inside & (np.abs(xyz[:, 0] - x) < 1e-12)].mean() for x in columns])
        k = np.flatnonzero(mean < 0.5)
        return columns[k[0] - 1] + (mean[k[0] - 1] - 0.5) / (mean[k[0] - 1] - mean[k[0]]) * (columns[k[0]] - columns[k[0] - 1]) if len(k) else 0.0

    start = time.perf_counter()
    steps = 0
    while front() < x_end and steps < max_steps:
        filling.step()
        steps += 1
    return filling, front(), steps, time.perf_counter() - start


def station_gradient(filling, a, b):

    """dp/dx between x = a and x = b of the pressure averaged over each section, at the present state."""

    u, p = filling.solve_flow()
    xyz = filling.ls.disc.node_xy
    columns = np.unique(np.round(xyz[:, 0], 12))
    mean = np.array([p[np.abs(xyz[:, 0] - x) < 1e-12].mean() for x in columns])
    return (np.interp(b, columns, mean) - np.interp(a, columns, mean)) / (b - a), u


def mass_error(filling, v0):
    h = filling.history
    t = np.array([e['t'] for e in h])
    entered = float(np.sum(np.array([e['flow_in'] for e in h]) * np.diff(np.r_[0.0, t])))
    return abs(h[-1]['volume'] - v0 - entered)


def test_slab_with_symmetry_planes_is_the_2d_slit():

    """Slab 2 x 0.5 x 0.1 with symmetry planes at z = 0 and z = 0.1 (hex8, 8 elements across the gap): the pressure gradient of the full melt is the
    lubrication one, 12 mu U / H^2 (-0.3 % with 8 elements across the gap), the volume follows the flow, and nothing varies across z (to 1e-13): the
    reinitialization used to amplify the rounding noise of the z modes (1e-15 to 1e-2 in ten steps) because the overshoot of phi in the melt (phi = 1.04, where
    phi (1 - phi) < 0) drove the compression with a normal that is noise where phi is flat; the coefficient is now clipped to [0, 1] and the 3D reinitialization has
    the tangential diffusion of the original scheme. That noise also cost 5 % of the pressure gradient."""

    L, H, W, U, mu = 2.0, 0.5, 0.1, 1.0, 2.0
    mesh = Mesh()
    mesh.generate3DMesh((L, H, W), (32, 8, 2), ElementType.hexahedron, order=1)
    inlet = mesh.boundary_faces(lambda x, y, z: x < 1e-9)
    walls = mesh.boundary_faces(lambda x, y, z: y < 1e-9 or y > H - 1e-9)
    sides = mesh.boundary_faces(lambda x, y, z: z < 1e-9 or z > W - 1e-9)
    filling, front, steps, seconds = run_filling(mesh, inlet, walls, sides, lambda x, y, z: (6 * U * y * (H - y) / H ** 2, 0.0, 0.0), mu, 1.4,
                                                 lambda c: (c[:, 1] > 1e-9) & (c[:, 1] < H - 1e-9), L)
    g, u = station_gradient(filling, 0.4, 1.0)
    exact = 12 * mu * U / H ** 2
    xyz = filling.ls.disc.node_xy
    across = max(np.abs(filling.ls.phi[np.abs(xyz[:, 2] - z) < 1e-9] - filling.ls.phi[np.abs(xyz[:, 2]) < 1e-9]).max() for z in (W / 2, W))
    across_u = np.abs(u[np.abs(xyz[:, 2] - W / 2) < 1e-9] - u[np.abs(xyz[:, 2]) < 1e-9]).max()
    mass = mass_error(filling, filling.v0)
    print(f"   dp/dx {-g / exact - 1:+.2%} of lubrication, variation across z: phi {across:.1e}, u {across_u:.1e}, mass {mass / (H * W):.1e}; "
          f"front {front:.3f}, {steps} steps, {seconds:.0f} s ({seconds / steps:.2f} s per step, {len(mesh.EL)} elements)")
    assert abs(-g / exact - 1) < 0.02
    assert across < 1e-8 and across_u < 1e-8
    assert mass < 5e-3 * H * W


def test_rectangular_duct_against_the_series():

    """Duct 0.5 x 0.3 (no slip on its four walls) (no slip on its four walls) filled with the exact profile of the fully developed flow: the pressure gradient in the full part is
    the one that the series solution gives for the flow rate that enters (hex8, 8 x 5 elements in the section: the profile sampled at the nodes carries
    6 % less than the exact one, and the gradient follows the flow rate that enters)."""

    a, b, L, mu, G = 0.5, 0.3, 1.5, 2.0, 40.0
    Q = duct_series(0.0, 0.0, a, b, G, mu)[1]
    mesh = Mesh()
    mesh.generate3DMesh((L, a, b), (24, 8, 5), ElementType.hexahedron, order=1)
    inlet = mesh.boundary_faces(lambda x, y, z: x < 1e-9)
    walls = mesh.boundary_faces(lambda x, y, z: min(y, a - y, z, b - z) < 1e-9)
    profile = lambda x, y, z: (float(duct_series(y, z, a, b, G, mu)[0]), 0.0, 0.0)
    inside = lambda c: (c[:, 1] > 1e-9) & (c[:, 1] < a - 1e-9) & (c[:, 2] > 1e-9) & (c[:, 2] < b - 1e-9)
    filling, front, steps, seconds = run_filling(mesh, inlet, walls, None, profile, mu, 1.1, inside, L)
    g, u = station_gradient(filling, 0.3, 0.8)
    q_in = filling.history[-1]['flow_in']
    expected = G * q_in / Q
    print(f"   dp/dx {-g:.2f} against G q / Q = {expected:.2f} ({-g / expected - 1:+.2%}); inlet flow rate {q_in / Q - 1:+.2%} of the series; "
          f"front {front:.3f}, {steps} steps, {seconds:.0f} s ({seconds / steps:.2f} s per step, {len(mesh.EL)} elements)")
    assert abs(-g / expected - 1) < 0.05
    assert abs(q_in / Q - 1) < 0.1


if __name__ == "__main__":
    tests = [test_slab_with_symmetry_planes_is_the_2d_slit, test_rectangular_duct_against_the_series]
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
