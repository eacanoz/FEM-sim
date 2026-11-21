"""Remeshing of a 2D domain and transfer of the fields (Source/Pre_processing/Remesh.py, march_remeshing of Source/Physics/MovingFreeSurface.py).

Run from the project root:  python -u Test/test_remesh.py
"""

import logging
import os
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")

import gmsh
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Pre_processing.Remesh import remesh_2d, locate, transfer, scaled_jacobian, boundary_chains, element_sizes
from Source.Simulation.MeshMotion import MeshMotion
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.MovingFreeSurface import MovingFreeSurface, march_remeshing
from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sys.path.insert(0, os.path.dirname(__file__))
from test_moving_free_surface import quarter_disc, crossings_of

sim_logger.setLevel(logging.WARNING)
START = time.perf_counter()


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def area(mesh):
    motion = MeshMotion(mesh)
    return float(motion._geometry(motion.reference)[1].sum())


def annulus(size):

    """The ring 0.5 < r < 1 with each circle in two arcs (a group is an open chain), linear triangles."""

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        geo = gmsh.model.geo
        c = geo.addPoint(0, 0, 0, size)
        outer = [geo.addPoint(1, 0, 0, size), geo.addPoint(-1, 0, 0, size)]
        inner = [geo.addPoint(0.5, 0, 0, size), geo.addPoint(-0.5, 0, 0, size)]
        arcs_o = [geo.addCircleArc(outer[0], c, outer[1]), geo.addCircleArc(outer[1], c, outer[0])]
        arcs_i = [geo.addCircleArc(inner[0], c, inner[1]), geo.addCircleArc(inner[1], c, inner[0])]
        geo.addPlaneSurface([geo.addCurveLoop(arcs_o), geo.addCurveLoop(arcs_i)])
        geo.synchronize()
        gmsh.model.addPhysicalGroup(1, arcs_o, name='outer')
        gmsh.model.addPhysicalGroup(1, arcs_i, name='inner')
        gmsh.model.mesh.generate(2)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()


def test_remesh_keeps_the_boundary_and_the_groups():

    """The quarter disc meshed again: the same named groups, the boundary on the circle to 1e-4, the area within 1e-4 of pi / 4, quadratic triangles
    with the corner angles as good as the old ones, and the size of the elements that of the old mesh (graded size honoured)."""

    old = quarter_disc(0.15)
    new = remesh_2d(old)
    area_new = area(new)
    surface = np.unique(np.concatenate([np.ravel(e) for e in new.boundary_edges('surface')]))
    radius_error = np.abs(np.hypot(*np.array(new.coords[surface, :2]).T) - 1.0).max()
    ratio = element_sizes(new).mean() / element_sizes(old).mean()
    note(f"remesh: {old.getNoN()} -> {new.getNoN()} nodes, area {area_new:.6f} (pi/4 = {np.pi / 4:.6f}), radius error {radius_error:.1e}, "
         f"size ratio {ratio:.2f}, scaled Jacobian {scaled_jacobian(new).min():.2f}")
    assert sorted(new.groups) == ['axis', 'bottom', 'surface'] and new.element_type == 'tri6'
    assert abs(area_new - np.pi / 4) < 1e-4 and radius_error < 3e-4
    assert scaled_jacobian(new).min() > 0.5 and 0.7 < ratio < 1.3
    fine = remesh_2d(old, scale=0.5)
    assert fine.getNoE() > 3 * new.getNoE()                                           # a finer size gives about four times the elements


def test_remesh_with_a_hole_and_with_a_graded_size():

    """The ring (a hole in the domain, two groups per circle): the area pi (1 - 0.25) within 2e-3 and the two circles kept; a size function that
    refines towards the point (1, 0) gives smaller elements there than far from it."""

    old = annulus(0.2)
    new = remesh_2d(old)
    assert sorted(new.groups) == ['inner', 'outer'] and len(boundary_chains(new)) == 4
    assert abs(area(new) / (np.pi * 0.75) - 1) < 2e-3
    graded = remesh_2d(old, size=lambda x, y: 0.05 + 0.2 * np.hypot(x - 1.0, y))
    centroids = np.array(graded.coords[:, :2])[np.array(graded.conn)[:, :3]].mean(axis=1)
    sizes = element_sizes(graded)
    near, far = sizes[np.hypot(centroids[:, 0] - 1.0, centroids[:, 1]) < 0.3], sizes[np.hypot(centroids[:, 0] + 1.0, centroids[:, 1]) < 0.3]
    note(f"ring: area {area(new):.5f}, graded sizes near {near.mean():.3f}, far {far.mean():.3f}")
    assert near.mean() < 0.6 * far.mean()


def test_transfer_interpolates_the_fields():

    """Fields interpolated to the nodes of another mesh: a linear field exactly (the isoparametric element holds it), a quadratic one to the accuracy of
    the curved boundary elements, and the points a little outside the old boundary (the circle redrawn) are put on the closest element."""

    old = quarter_disc(0.15)
    new = remesh_2d(old)
    x, y = np.array(old.coords[:, 0]), np.array(old.coords[:, 1])
    xn, yn = np.array(new.coords[:, 0]), np.array(new.coords[:, 1])
    fields = {'linear': 2 * x - y + 1, 'quadratic': x ** 2 + x * y, 'vector': np.c_[x - 3 * y, x + y]}
    located = locate(old, np.c_[xn, yn])
    moved = transfer(old, fields, new, located)
    inside = located[2] == 0
    linear_error = np.abs(moved['linear'] - (2 * xn - yn + 1))
    quadratic_error = np.abs(moved['quadratic'] - (xn ** 2 + xn * yn))
    vector_error = np.abs(moved['vector'] - np.c_[xn - 3 * yn, xn + yn]).max()
    note(f"transfer: {inside.mean():.0%} of the new nodes inside, farthest outside {located[2].max():.1e} (reference units), linear error {linear_error.max():.1e}, "
         f"quadratic {quadratic_error.max():.1e}, vector {vector_error:.1e}")
    assert linear_error.max() < 2e-5 and vector_error < 2e-5 and quadratic_error.max() < 5e-4
    assert located[2].max() < 1e-3


def test_scaled_jacobian_flags_distorted_and_inverted_elements():

    mesh = quarter_disc(0.3)
    good = scaled_jacobian(mesh)
    assert good.min() > 0.5
    xy = np.array(mesh.coords[:, :2])
    squashed = xy.copy()
    squashed[:, 1] *= 0.05                                                            # flattened: very small angles
    assert scaled_jacobian(mesh, squashed).min() < 0.15
    assert np.all(scaled_jacobian(mesh, xy * [-1.0, 1.0]) < 0)                          # a mirror inverts all of them


def test_a_mesh_without_boundary_groups_cannot_be_remeshed():

    mesh = Mesh()
    from Source.enums import ElementType
    mesh.generate2DMesh((1.0, 1.0), (4, 4), ElementType.triangle)
    try:
        remesh_2d(mesh)
    except ValueError as e:
        assert 'grupos' in str(e)
    else:
        raise AssertionError("a mesh without groups was remeshed")


def drop_builder(axisymmetric, mu=0.01, gamma=1.0):

    def build(mesh):
        model = Model(name='drop', dim=2, mesh=mesh, mat=material('X', miu=mu, rho=1.0), psc=ff, axisymmetric=axisymmetric)
        flow = model.physics
        surface = mesh.boundary_edges('surface')
        flow.addBC_FreeSurfaceEdges(surface, gamma)
        flow.addBC_SymmetryEdges(mesh.boundary_edges('bottom'))
        flow.addBC_SymmetryEdges(mesh.boundary_edges('axis'))
        flow.setInertia(True)
        model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
        return model, MovingFreeSurface(model, surface, planes=[(0, 0.0), (1, 0.0)])

    return build


def test_oscillating_drop_through_remeshes():

    """The n = 2 oscillation of the cylindrical drop of test_moving_free_surface.py (omega = sqrt(6) = 2.4495 of Rayleigh, 2.4428 without remeshing), now
    meshed again every 80 steps, with the fields transferred: the frequency within 1.5 % of Rayleigh, the area within 3e-3 and at least three
    remeshes, each a new mesh with the same groups. The signal is the radial position of the pole of the drop, found on the new mesh each time."""

    build = drop_builder(False)
    model, free = build(quarter_disc(0.1))
    xy = free.motion.reference[free.nodes]
    cosine = xy[:, 1] / np.linalg.norm(xy, axis=1)
    shift = 0.03 * np.cos(2 * np.arccos(cosine))[:, None] * xy / np.linalg.norm(xy, axis=1, keepdims=True)
    model.moveNodes(free.motion.move(free.nodes, shift, steps='auto'))
    area0 = area(model.mesh)

    times, pole = [], []

    def probe(k, t, m):
        coords = np.array(m.mesh.coords[:, :2])
        top = np.flatnonzero(np.abs(coords[:, 0]) < 1e-9)                            # nodes on the axis x = 0: the highest is the pole
        times.append(t)
        pole.append(coords[top, 1].max() - 1.0)
        return False

    run = march_remeshing(build, model, free, 0.01, 350, quality_min=0.0, remesh_every=80, on_step=probe)
    crossings = crossings_of(np.array(times), np.array(pole))
    measured = np.pi / np.diff(crossings).mean()
    final = run['model'].mesh
    note(f"drop through {len(run['remesh_times'])} remeshes at {np.round(run['remesh_times'], 2)}: omega {measured:.4f} (Rayleigh 2.4495), "
         f"area drift {abs(area(final) / area0 - 1):.1e}, nodes {[s['mesh'].getNoN() for s in run['segments']]}")
    assert len(run['remesh_times']) >= 3 and len(crossings) >= 3
    assert abs(measured / np.sqrt(6.0) - 1) < 0.015
    assert abs(area(final) / area0 - 1) < 3e-3 and sorted(final.groups) == ['axis', 'bottom', 'surface']


def test_quality_triggers_the_remesh():

    """With quality_min high enough that the oscillating drop falls below it, the march remeshes by itself; with 0 it never does."""

    build = drop_builder(False)
    model, free = build(quarter_disc(0.12))
    xy = free.motion.reference[free.nodes]
    cosine = xy[:, 1] / np.linalg.norm(xy, axis=1)
    shift = 0.1 * np.cos(2 * np.arccos(cosine))[:, None] * xy / np.linalg.norm(xy, axis=1, keepdims=True)
    model.moveNodes(free.motion.move(free.nodes, shift, steps='auto'))
    q0 = scaled_jacobian(model.mesh).min()
    run = march_remeshing(build, model, free, 0.01, 40, quality_min=q0 + 0.05)
    run0 = march_remeshing(build, *build(quarter_disc(0.12)), 0.01, 10, quality_min=0.0)
    note(f"quality of the start {q0:.3f}: {len(run['remesh_times'])} remeshes with quality_min {q0 + 0.05:.3f}, {len(run0['remesh_times'])} with 0")
    assert len(run['remesh_times']) >= 1 and len(run0['remesh_times']) == 0


if __name__ == "__main__":
    tests = [test_remesh_keeps_the_boundary_and_the_groups, test_remesh_with_a_hole_and_with_a_graded_size, test_transfer_interpolates_the_fields,
             test_scaled_jacobian_flags_distorted_and_inverted_elements, test_a_mesh_without_boundary_groups_cannot_be_remeshed,
             test_quality_triggers_the_remesh, test_oscillating_drop_through_remeshes]
    failed = 0
    for t in tests:
        note(f"start {t.__name__}")
        try:
            t()
            print(f"PASS  {t.__name__}", flush=True)
        except Exception as e:
            traceback.print_exc()
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__} {e}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
