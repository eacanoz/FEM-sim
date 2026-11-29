"""Block 7 of docs/PLAN_LIMITACIONES.md: the memory of a surface that moves (the discarded systems are collected at once), the retry of the free
surface when the flow does not converge, and the mesh tools of a moving domain.

Run from the project root:  python Test/test_free_surface_limits.py
"""

import gc
import logging
import os
import sys
import weakref

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.FreeSurface import FreeSurface, AnnularFreeSurface
from Source.Pre_processing.AnnularDie import annular_die_mesh
from Source.enums import StudyType, ProblemType
from Source.logger_config import sim_logger
from test_free_surface import extrusion_mesh
from test_free_surface_3d import swell_case
from test_viscoelastic import mesh2

sim_logger.setLevel(logging.ERROR)


def flow_model():

    """A small channel with inertia: its system has nonlinear terms, which hold the system and are held by it."""

    mesh = mesh2((1.0, 1.0), (6, 6))
    model = Model(name='channel', dim=2, mesh=mesh, mat=material('X', miu=0.1, rho=1.0), psc=ff)
    flow = model.physics
    flow.setInertia(True)
    flow.addBC_NoSlipEdges(mesh.boundary_edges(lambda x, y: y < 1e-9 or y > 1 - 1e-9))
    flow.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: x < 1e-9), lambda x, y: (4 * y * (1 - y), 0.0))
    flow.addBC_OutletEdges(mesh.boundary_edges(lambda x, y: x > 1 - 1e-9), 0.0)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear)
    return model, mesh


def test_a_discarded_system_is_collected_at_once():

    """The terms of a system hold it and it holds them: a cycle that the generational collector frees late, and the terms hold the arrays
    (hundreds of MB per iteration of a 3D viscoelastic surface: 31 GB in 27 iterations of 90 000 unknowns). Moving the nodes of a model above
    `collect_above_dofs` frees its system at once; below it waits for the collector (here switched off to see the cycle)."""

    gc.collect()
    gc.disable()
    try:
        for threshold, expect_alive in ((10 ** 9, True), (0, False)):
            model, mesh = flow_model()
            model.collect_above_dofs = threshold
            model.solve()
            reference = weakref.ref(model._system())
            model.moveNodes(np.array([n.coor[:2] for n in mesh.NL]))
            alive = reference() is not None
            print(f"   umbral {threshold}: el sistema descartado sigue vivo tras moveNodes: {alive}")
            assert alive == expect_alive, threshold
            del model
            gc.collect()
            assert reference() is None
    finally:
        gc.enable()


def fail_on(model, calls):

    """Makes the solves number `calls` (1-based) of the model report that the flow did not converge, and leaves garbage in its fields."""

    original, counter = model.solve, {'n': 0}

    def solve(*args, **kwargs):
        counter['n'] += 1
        original(*args, **kwargs)
        if counter['n'] in calls:
            model.nonlinear_converged = False
            for field in model.physics.var.values():
                field.updateField(np.asarray(field.values, dtype=float) * 1e3)

    model.solve = solve
    return counter


def plane_surface():
    mesh = extrusion_mesh(0.1, 0.5, 6.0, 10.0, False)
    model = Model(name='swell', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=1.0), psc=ff)
    flow = model.physics
    flow.addBC_NoSlipEdges(mesh.boundary_edges('wall'))
    flow.addBC_VelocityEdges(mesh.boundary_edges('inlet'), lambda x, y: (1.5 * (1 - y ** 2), 0.0))
    flow.addBC_SymmetryEdges(mesh.boundary_edges('axis'))
    flow.addBC_OutletEdges(mesh.boundary_edges('outlet'), 0.0)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear)
    return FreeSurface(model, mesh.boundary_edges('surface'), lip=0.0), model


def test_the_free_surface_retries_with_a_smaller_relaxation():

    """The flow fails on a new surface: the previous surface and fields come back and the step is taken again with half the relaxation. The fixed
    point does not depend on the relaxation, so the swell is that of the run without failures; without retries, or at the first solve, it
    returns False as before."""

    surface, model = plane_surface()
    assert surface.solve(max_iterations=60, tol=1e-6, progress=False)
    swell, iterations = surface.swell(), len(surface.history)

    surface, model = plane_surface()
    counter = fail_on(model, {4})
    converged = surface.solve(max_iterations=60, tol=1e-6, progress=False)
    print(f"   sin fallo: {iterations} iteraciones, hinchamiento {swell:.6f}; con un fallo en la cuarta resolucion: {len(surface.history)} "
          f"iteraciones, hinchamiento {surface.swell():.6f}, relajacion {surface.relaxation}")
    assert converged and surface.relaxation == 0.5 and abs(surface.swell() - swell) < 2e-5 and len(surface.history) > iterations - 1

    surface, model = plane_surface()
    fail_on(model, {4, 7})
    assert surface.solve(max_iterations=60, tol=1e-6, progress=False) and surface.relaxation == 0.25

    surface, model = plane_surface()
    fail_on(model, {4})
    assert surface.solve(max_iterations=60, tol=1e-6, progress=False, retries=0) is False

    surface, model = plane_surface()
    fail_on(model, {1})
    assert surface.solve(max_iterations=60, tol=1e-6, progress=False) is False and surface.relaxation == 1.0

    surface, model = plane_surface()
    fail_on(model, {3, 5, 7, 9, 11})                                    # more failures than retries
    assert surface.solve(max_iterations=60, tol=1e-6, progress=False, retries=2) is False and surface.relaxation == 0.25


def test_the_annular_and_3d_surfaces_retry_too():

    # annular, plug flow (nothing moves, so the retry must leave it unmoved)
    mesh = annular_die_mesh(4.0, 6.0, 10.0, 8.0, 0.05, 0.4, dist_min=0.02, dist_max=2.0)
    model = Model(name='parison', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=1.0), psc=ff, axisymmetric=True)
    flow = model.physics
    flow.addBC_VelocityEdges(mesh.boundary_edges('inlet'), lambda x, y: (0.0, 1.0))
    flow.addBC_SymmetryEdges(mesh.boundary_edges('inner_wall'))
    flow.addBC_SymmetryEdges(mesh.boundary_edges('outer_wall'))
    flow.addBC_OutletEdges(mesh.boundary_edges('outlet'), 0.0)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear)
    surface = AnnularFreeSurface(model, mesh.boundary_edges('inner_surface'), mesh.boundary_edges('outer_surface'), lip=0.0)
    fail_on(model, {2})
    surface.solve(max_iterations=4, tol=-1.0, progress=False)             # tol < 0: it never stops by itself, so the failure comes in the middle
    assert surface.relaxation == 0.5 and abs(surface.swell()[0] - 1.0) < 1e-9

    # 3D, plug flow in a rectangular die
    surface, mesh, model = swell_case('rect', (1.0, 0.6), slip=True, n=2, n_up=3, n_down=4, L1=2.0, L2=3.0)
    fail_on(model, {2})
    surface.solve(max_iterations=3, tol=-1.0, progress=False)
    assert surface.relaxation == 0.5
    assert max(np.max(np.abs(d)) for d in surface.displacement()) < 1e-9 and abs(surface.swell() - 1.0) < 1e-9


if __name__ == "__main__":
    tests = [test_a_discarded_system_is_collected_at_once, test_the_free_surface_retries_with_a_smaller_relaxation,
             test_the_annular_and_3d_surfaces_retry_too]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
