"""Mixing analysis (Source/Post_processing/Mixing.py): locating many points, particle paths and material lines in flows with exact
solutions (rotation, shear, elongation, a field that changes with time), the residence-time distribution of a Poiseuille channel
against the exact one, the measures of segregation, the flow-type field, and particles in a stirred tank swept by a moving impeller.

Run from the project root:  python Test/test_mixing.py
"""

import logging
import os
import sys
import tempfile
import traceback

import matplotlib
matplotlib.use("Agg")

import numpy as np
import gmsh

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Pre_processing import Shapes
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.MovingBody import MovingBody, RigidMotion, quasi_steady_sweep
from Source.Post_processing import Mixing
from Source.Post_processing.Analysis import Locator
from Source.enums import ElementType, StudyType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)


def square(n=20, size=2.0):

    mesh = Mesh()
    mesh.generate2DMesh((size, size), (n, n), ElementType.triangle)
    return mesh, np.array(mesh.coords[:, :2]) - 0.5 * size          # coordinates about the centre


def test_locator_agrees_with_the_one_of_analysis():

    """The k-d tree locator finds the same points inside and outside as Analysis.Locator and interpolates a linear field exactly, in 2D
    (triangles and quadrilaterals) and 3D (hexahedra split in tetrahedra); a guessed cell is used when right and ignored when wrong."""

    rng = np.random.default_rng(1)
    for element in (ElementType.triangle, ElementType.quadrilateral):
        mesh = Mesh()
        mesh.generate2DMesh((2.0, 1.0), (13, 7), element)
        loc = Mixing.PointLocator(mesh)
        points = rng.random((400, 2)) * [2.4, 1.4] - 0.2
        cells, bary = loc.locate(points)
        ids, _ = Locator(mesh).locate(points)
        assert np.array_equal(cells < 0, ids[:, 0] < 0)
        xy = np.array(mesh.coords[:, :2])
        field = 3.0 * xy[:, 0] - 2.0 * xy[:, 1] + 1.0
        inside = cells >= 0
        exact = 3.0 * points[inside, 0] - 2.0 * points[inside, 1] + 1.0
        assert np.allclose(loc.interpolate(field, cells[inside], bary[inside]), exact, atol=1e-12)
        again, _ = loc.locate(points, guess=np.where(inside, cells, 0))
        assert np.array_equal(again, cells)

    mesh = Mesh()
    mesh.generate3DMesh((1.0, 1.0, 1.0), (4, 4, 4), ElementType.hexahedron)
    loc = Mixing.PointLocator(mesh)
    points = rng.random((300, 3)) * 1.2 - 0.1
    cells, bary = loc.locate(points)
    ids, _ = Locator(mesh).locate(points)
    assert np.array_equal(cells < 0, ids[:, 0] < 0)
    xyz = np.array(mesh.coords)
    inside = cells >= 0
    assert np.allclose(loc.interpolate(xyz @ [1.0, 2.0, 3.0], cells[inside], bary[inside]), points[inside] @ [1.0, 2.0, 3.0])


def test_paths_and_material_lines_in_exact_flows():

    """Linear velocity fields are interpolated exactly, so the only error is the Runge-Kutta one:
    rotation u = (-y, x): half a turn takes a point to its opposite, no stretch, lambda = 0;
    shear u = (y, 0): a vertical line stretches to sqrt(1 + gamma^2), strain = gamma, lambda = 0.5;
    planar elongation u = (x, -y): a horizontal line stretches as e^t, lambda = 1, efficiency 1/sqrt(2) (the 2D maximum);
    rotation about z in 3D, on tetrahedra."""

    mesh, xy = square()
    rotation = Mixing.FlowHistory(mesh, np.stack([-xy[:, 1], xy[:, 0]], axis=1))
    start = np.array([[1.5, 1.0], [1.0, 1.3], [1.6, 1.6]])
    tracks = Mixing.track(rotation, start, t_end=np.pi, dt=np.pi / 50)
    assert np.allclose(tracks.positions[-1], 2.0 - start, atol=1e-6), tracks.positions[-1]
    assert np.all(np.abs(tracks.log_stretch[-1]) < 1e-6) and np.all(tracks.flow_type < 1e-12)

    shear = Mixing.FlowHistory(mesh, np.stack([xy[:, 1], 0.0 * xy[:, 0]], axis=1))
    tracks = Mixing.track(shear, [[1.0, 1.0]], t_end=1.5, dt=0.1, directions=[[0.0, 1.0]])
    assert abs(tracks.log_stretch[-1, 0] - 0.5 * np.log(1.0 + 1.5 ** 2)) < 1e-6
    assert abs(tracks.strain[-1, 0] - 1.5) < 1e-12 and abs(tracks.flow_type[0] - 0.5) < 1e-12

    elongation = Mixing.FlowHistory(mesh, np.stack([xy[:, 0], -xy[:, 1]], axis=1))
    tracks = Mixing.track(elongation, [[1.0, 1.5]], t_end=1.0, dt=0.05, directions=[[1.0, 0.0]])
    assert abs(tracks.positions[-1, 0, 1] - (1.0 + 0.5 * np.exp(-1.0))) < 1e-6
    assert abs(tracks.log_stretch[-1, 0] - 1.0) < 1e-6
    assert abs(tracks.flow_type[0] - 1.0) < 1e-12 and abs(tracks.efficiency[0] - 1.0 / np.sqrt(2.0)) < 1e-9

    box = Mesh()
    box.generate3DMesh((2.0, 2.0, 1.0), (6, 6, 3), ElementType.hexahedron)
    xyz = np.array(box.coords) - [1.0, 1.0, 0.0]
    spin = Mixing.FlowHistory(box, np.stack([-xyz[:, 1], xyz[:, 0], 0.0 * xyz[:, 2]], axis=1))
    tracks = Mixing.track(spin, [[1.7, 1.0, 0.4]], t_end=0.5 * np.pi, dt=np.pi / 40)
    assert np.allclose(tracks.positions[-1, 0], [1.0, 1.7, 0.4], atol=1e-6), tracks.positions[-1]


def test_a_field_that_changes_with_time_and_repeats():

    """u = (1, 0) at t = 0 and (0, 1) at t = 0.5, period 1: linear in time between them, so one period moves a point by (1/2, 1/2)
    and three periods by (3/2, 3/2); without the period the field stays (0, 1) after t = 0.5. A point that crosses the wall leaves
    at the time it reaches it."""

    mesh, xy = square(size=4.0)
    ex = np.stack([np.ones(len(xy)), np.zeros(len(xy))], axis=1)
    ey = ex[:, ::-1].copy()
    periodic = Mixing.FlowHistory(mesh, [ex, ey], [0.0, 0.5], period=1.0)
    tracks = Mixing.track(periodic, [[0.2, 0.2]], t_end=3.0, dt=0.01, save_every=100)
    assert np.allclose(tracks.positions[:, 0] - 0.2, np.outer(tracks.times, [0.5, 0.5]), atol=1e-9), tracks.positions
    once = Mixing.FlowHistory(mesh, [ex, ey], [0.0, 0.5])
    assert np.allclose(once.velocity([[1.0, 1.0]], 2.0), [[0.0, 1.0]])

    uniform = Mixing.FlowHistory(mesh, ex)
    tracks = Mixing.track(uniform, [[0.5, 1.0], [2.0, 2.0]], t_end=5.0, dt=0.25)
    assert np.allclose(tracks.exit_time, [3.5, 2.0], atol=0.25 / 2 ** 4), tracks.exit_time
    assert np.all(np.isnan(tracks.positions[-1])) and np.allclose(tracks.exit_position[:, 0], 4.0, atol=0.02)


def test_residence_time_of_a_poiseuille_channel():

    """Plane Poiseuille flow (L = 2, H = 1, mean velocity U = 1) solved with Taylor-Hood: particles released at the inlet with their
    flow rate as weight. Exact: the particle at height eta takes L / u(eta), the weights add up to Q = U H, the mean residence time
    is V / Q = L / U, the shortest L / (1.5 U), and the cumulative distribution is F(t) = 3 e^2 - 2 e^3 between the two heights
    e = (1 -+ sqrt(1 - 2 L / (3 U t))) / 2 where u = L / t."""

    L, H, U = 2.0, 1.0, 1.0
    mesh = Mesh()
    mesh.generate2DMesh((L, H), (16, 8), ElementType.triangle, order=2)
    model = Model(name='canal', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=0.0), psc=ff)
    flow = model.physics
    flow.addBC_NoSlipEdges(mesh.boundary_edges(lambda x, y: y < 1e-9 or y > H - 1e-9))
    flow.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: x < 1e-9), lambda x, y: (6.0 * U * y * (H - y) / H ** 2, 0.0))
    flow.addBC_OutletEdges(mesh.boundary_edges(lambda x, y: x > L - 1e-9))
    model.solverConfiguration(Study=StudyType.steady_state, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    model.solve()

    points, weights = Mixing.inlet_particles(model, lambda x, y: x < 1e-9, 400)
    assert abs(weights.sum() - U * H) < 0.01, weights.sum()
    tracks = Mixing.track(Mixing.FlowHistory.from_model(model), points, t_end=60 * L / U, dt=L / U / 40, weights=weights,
                          save_every=100)
    rtd = tracks.residence_time(bins=60)
    print(f"    mean {rtd['mean']:.4f} (exact {L / U}), minimum {rtd['minimum']:.4f} (exact {L / (1.5 * U):.4f}), "
          f"exited {rtd['exited']:.4f}")
    assert abs(rtd['mean'] / (L / U) - 1.0) < 0.02, rtd['mean']
    assert abs(rtd['minimum'] / (L / (1.5 * U)) - 1.0) < 0.02, rtd['minimum']
    assert rtd['exited'] > 0.995
    for t in (1.4, 1.6, 2.0, 3.0, 6.0):
        root = np.sqrt(1.0 - 2.0 * L / (3.0 * U * t))
        e1, e2 = 0.5 * (1.0 - root), 0.5 * (1.0 + root)
        exact = (3 * e2 ** 2 - 2 * e2 ** 3) - (3 * e1 ** 2 - 2 * e1 ** 3)
        F = np.interp(t, rtd['t_sorted'], rtd['F_sorted'])
        assert abs(F - exact) < 0.03, (t, F, exact)
    assert abs(np.sum(rtd['E'] * np.diff(rtd['t_edges'])) - 1.0) < 1e-9


def test_measures_of_segregation():

    """Two halves: entropy index 0, intensity 1. Random labels: entropy index near 1, intensity about 1 / (particles per cell).
    Stripes: thinner stripes give a smaller scale of segregation. Three groups work with the entropy index."""

    rng = np.random.default_rng(0)
    points = rng.random((40000, 2))
    unit = ([0.0, 0.0], [1.0, 1.0])
    halves = Mixing.segregation(points, points[:, 0] < 0.5, cells=10, bounds=unit)
    assert halves['entropy_index'] < 1e-12 and abs(halves['intensity'] - 1.0) < 1e-9
    mixed = Mixing.segregation(points, rng.random(len(points)) < 0.5, cells=10)
    assert mixed['entropy_index'] > 0.99 and mixed['intensity'] < 3.0 / 400, mixed
    wide = Mixing.segregation(points, np.floor(points[:, 0] * 4) % 2 == 0, cells=40, bounds=unit)['scale']
    thin = Mixing.segregation(points, np.floor(points[:, 0] * 8) % 2 == 0, cells=40, bounds=unit)['scale']
    assert 0.4 < thin / wide < 0.6, (wide, thin)
    three = Mixing.segregation(points, np.floor(points[:, 1] * 3), cells=6, bounds=unit)
    assert three['entropy_index'] < 1e-12 and three['fraction'].shape == (6, 6)


def test_flow_type_and_velocity_gradient_fields():

    """Nodal lambda of the exact fields: 0 in rotation, 0.5 in shear, 1 in elongation; the nodal gradient of a linear field is exact."""

    mesh, xy = square(8)
    for velocity, expected in ((np.stack([-xy[:, 1], xy[:, 0]], 1), 0.0), (np.stack([xy[:, 1], 0 * xy[:, 0]], 1), 0.5),
                               (np.stack([xy[:, 0], -xy[:, 1]], 1), 1.0)):
        assert np.allclose(Mixing.flow_type(mesh, velocity), expected, atol=1e-12)
    L = Mixing.velocity_gradient(mesh, np.stack([2 * xy[:, 0] + 3 * xy[:, 1], -xy[:, 0] - 2 * xy[:, 1]], 1))
    assert np.allclose(L, [[2.0, 3.0], [-1.0, -2.0]])


def test_particles_in_a_tank_stirred_by_a_moving_impeller():

    """A two-blade impeller in a closed tank, creeping flow swept over half a turn (its period): particles of the left half, released
    outside the blades, carried for two turns. Almost none leaves the tank, none ends inside a blade (the ones carried in by the
    interpolation between angles are put back on the surface), lines stretch, the halves mix, the
    mean flow type lies between rotation and elongation, and the particles are written for ParaView."""

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.occ.addDisk(0, 0, 0, 1.0, 1.0)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.06)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.06)
        gmsh.model.mesh.generate(2)
        mesh = Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()

    model = Model(name='tanque', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=0.0), psc=ff)
    flow = model.physics
    flow.addBC_NoSlipEdges(mesh.boundary_edges())
    flow.addMovingBody(MovingBody(Shapes.impeller(2, 0.6, 0.12, 0.15), RigidMotion((0.0, 0.0), omega=1.0)))
    model.solverConfiguration(Study=StudyType.steady_state, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    period = np.pi
    sweep = quasi_steady_sweep(model, np.linspace(0.0, period, 13)[:-1])
    history = Mixing.FlowHistory.from_sweep(model, sweep, period=period)

    start = Mixing.seed_points(model, 600, region=lambda x, y: x < 0.0)
    assert not history.inside_bodies(start, 0.0).any() and np.all(start[:, 0] < 0.0)
    tracks = Mixing.track(history, start, t_end=4 * np.pi, dt=np.pi / 120, save_every=60)
    lost = tracks.exited.mean()
    trapped = tracks.inside_bodies(history)
    before = Mixing.segregation(np.concatenate([start, -start]), np.arange(1200) < 600, cells=8, bounds=([-1, -1], [1, 1]))
    after = Mixing.segregation(np.concatenate([tracks.positions[-1], -start]), np.arange(1200) < 600, cells=8,
                               bounds=([-1, -1], [1, 1]))
    print(f"    lost {lost:.1%}, trapped {trapped:.1%}, put back out of a blade {tracks.pushes.sum() / len(start):.2f} times per particle, mean ln stretch {np.nanmean(tracks.log_stretch[-1]):.2f}, "
          f"flow type {np.nanmean(tracks.flow_type):.2f}, entropy index {before['entropy_index']:.2f} -> {after['entropy_index']:.2f}")
    assert lost < 0.02 and trapped == 0.0, (lost, trapped)
    assert np.nanmean(tracks.log_stretch[-1]) > 0.5
    assert 0.1 < np.nanmean(tracks.flow_type) < 0.9
    assert after['entropy_index'] > before['entropy_index'] + 0.1

    folder = tempfile.mkdtemp()
    pvd = tracks.to_vtk(os.path.join(folder, 'particulas'), labels=start[:, 1] > 0)
    assert os.path.exists(pvd) and len([f for f in os.listdir(folder) if f.endswith('.vtu')]) == len(tracks.times)


if __name__ == "__main__":
    tests = [test_locator_agrees_with_the_one_of_analysis, test_paths_and_material_lines_in_exact_flows,
             test_a_field_that_changes_with_time_and_repeats, test_residence_time_of_a_poiseuille_channel,
             test_measures_of_segregation, test_flow_type_and_velocity_gradient_fields,
             test_particles_in_a_tank_stirred_by_a_moving_impeller]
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
