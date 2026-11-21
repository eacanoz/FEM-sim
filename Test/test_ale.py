"""ALE time stepping (Source/Simulation/ALE.py, Model.moveNodes(xy, dt), the mesh velocity in the convection of the flow): the fluid crosses
the moving mesh at u - w.

Run from the project root:  python Test/test_ale.py
"""

import logging
import os
import sys
import traceback

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.HeatTransfer import ht
from Source.Physics.Viscoelastic import ve
from Source.Physics.Physics import FieldConvectionTerm
from Source.Physics.FlowKernel import CompiledFlowResidual
from Source.Simulation.ALE import ale_march
from Source.Simulation.MeshMotion import MeshMotion
from Source.enums import ElementType, StudyType, ProblemType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)


def square(n, size=1.0, element=ElementType.quadrilateral):
    mesh = Mesh()
    mesh.generate2DMesh((size, size), (n, n), element)
    return mesh


def cavity(n, speed, frame=(0.0, 0.0), mu=0.01):

    """Lid-driven cavity (Re = 100 with the lid at 1) seen from a frame that moves with `frame`: walls at the frame velocity, lid at speed + frame."""

    mesh = square(n)
    model = Model(name='cavity', dim=2, mesh=mesh, mat=material('X', miu=mu, rho=1.0), psc=ff)
    flow = model.physics
    flow.setInertia(True)
    v = np.asarray(frame, dtype=float)
    flow.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: x < 1e-9 or x > 1 - 1e-9 or y < 1e-9), tuple(v))
    flow.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: y > 1 - 1e-9), tuple(v + [speed, 0.0]))
    flow.initField('u', tuple(v))
    model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    return model, mesh


def test_a_mesh_that_moves_like_a_rigid_body_does_not_change_the_flow():

    """Galilean invariance: the cavity seen from a frame that translates with V (the mesh moves at V, every velocity is V more) gives, at
    every step, the velocity of the fixed frame plus V and the same pressure to solver precision. Without the mesh velocity in the convection
    it would not. Compiled and numpy residual."""

    V = np.array([0.7, -0.3])
    dt, steps, n = 0.05, 6, 8
    for compiled in (True, False):
        from Source.Physics.FluidFlow import FlowTerm
        FlowTerm.compiled = compiled
        try:
            fixed, mesh0 = cavity(n, 1.0)
            run0 = ale_march(fixed, lambda t, xy: xy, dt, steps)
            moving, mesh1 = cavity(n, 1.0, frame=V)
            run1 = ale_march(moving, lambda t, xy: xy + V * dt, dt, steps)
        finally:
            FlowTerm.compiled = True
        du = np.abs(run1['fields']['u'] - V - run0['fields']['u']).max()
        dp = np.abs(run1['fields']['p'] - run0['fields']['p']).max()
        print(f"   {'compiled' if compiled else 'numpy'}: |u - V - u_fixed| {du:.1e}, |p - p_fixed| {dp:.1e}, velocity of the cavity {np.abs(run0['fields']['u'][-1]).max():.3f}")
        assert np.abs(run0['fields']['u'][-1]).max() > 0.2                          # the flow has started: the comparison means something
        assert du < 1e-8 and dp < 1e-7
        assert np.allclose(run1['coords'][-1] - run1['coords'][0], V * dt * steps)


def test_without_the_mesh_velocity_the_translation_changes_the_flow():

    """The check above can fail: the same moving run with the mesh velocity switched off differs from the fixed frame by order one."""

    V = np.array([0.7, -0.3])
    dt, steps, n = 0.05, 6, 8
    fixed, _ = cavity(n, 1.0)
    run0 = ale_march(fixed, lambda t, xy: xy, dt, steps)
    moving, _ = cavity(n, 1.0, frame=V)
    state = {'w': None}

    class Off(Model):
        pass

    def motion(t, xy):
        return xy + V * dt

    original = Model.moveNodes
    Model.moveNodes = lambda self, xy, dt=None: original(self, xy, None)         # drops dt: no mesh velocity
    try:
        run1 = ale_march(moving, motion, dt, steps)
    finally:
        Model.moveNodes = original
    du = np.abs(run1['fields']['u'] - V - run0['fields']['u']).max()
    print(f"   without w: |u - V - u_fixed| {du:.2e}")
    assert du > 1e-2


def taylor_green_run(n, dt, T, amplitude, ale=True):

    """Taylor-Green vortex (exact solution, slip walls) on [0, pi]^2 with the interior nodes moving as a smooth oscillation of the given amplitude
    (relative to the element size): the physics does not depend on the mesh. Returns the largest velocity error at T."""

    nu = 0.1
    mesh = square(n, np.pi)
    model = Model(name='tg', dim=2, mesh=mesh, mat=material('X', miu=nu, rho=1.0), psc=ff)
    flow = model.physics
    flow.setInertia(True)
    for selector in (lambda x, y: x < 1e-9, lambda x, y: x > np.pi - 1e-9, lambda x, y: y < 1e-9, lambda x, y: y > np.pi - 1e-9):
        flow.addBC_SymmetryEdges(mesh.boundary_edges(selector))
    flow.setPressureReference((np.pi / 2, np.pi / 2), -0.5)

    def exact(x, y, t):
        F = np.exp(-2 * nu * t)
        return np.c_[np.sin(x) * np.cos(y) * F, -np.cos(x) * np.sin(y) * F]

    flow.initField('u', lambda x, y: tuple(exact(np.array([x]), np.array([y]), 0.0)[0]))
    model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    reference = np.array(mesh.coords[:, :2])
    h = np.pi / n
    inside = (reference > 1e-9).all(axis=1) & (reference < np.pi - 1e-9).all(axis=1)

    def motion(t, xy):
        new = reference.copy()                                                      # the boundary stays; the interior swings
        new[inside] += amplitude * h * np.c_[np.sin(2 * np.pi * t / T + reference[inside, 1]),
                                             np.cos(2 * np.pi * t / T + reference[inside, 0])] * np.sin(np.pi * reference[inside] / np.pi) .prod(axis=1)[:, None]
        return new

    if not ale:
        original = Model.moveNodes
        Model.moveNodes = lambda self, xy, dt=None: original(self, xy, None)
    try:
        run = ale_march(model, motion, dt, int(round(T / dt)))
    finally:
        if not ale:
            Model.moveNodes = original
    xy = run['coords'][-1]                                                          # the nodes have moved: the exact solution at their place
    return np.abs(run['fields']['u'][-1] - exact(xy[:, 0], xy[:, 1], T)).max(), run


def test_deforming_mesh_gives_the_exact_vortex():

    """The Taylor-Green vortex, an exact solution, on a mesh whose interior nodes swing by 0.3 of an element (a mesh speed of the order of
    the velocity of the vortex). With the ALE convection the error is small and falls with the time step (0.7e-2, 0.4e-2, 0.3e-2 for dt = 0.1,
    0.025, 0.0125, towards the spatial error of the distorted mesh); without it the error is 3e-2 and does not move with dt: the mesh motion
    is an inconsistency, not a discretization error."""

    n, T = 12, 0.5
    fixed, _ = taylor_green_run(n, 0.05, T, amplitude=0.0)
    coarse, run = taylor_green_run(n, 0.1, T, amplitude=0.3)
    fine, _ = taylor_green_run(n, 0.025, T, amplitude=0.3)
    off_coarse, _ = taylor_green_run(n, 0.1, T, amplitude=0.3, ale=False)
    off_fine, _ = taylor_green_run(n, 0.025, T, amplitude=0.3, ale=False)
    moved = np.abs(run['coords'][-1] - run['coords'][0]).max()
    print(f"   fixed mesh {fixed:.2e}; moving mesh with ALE {coarse:.2e} (dt 0.1), {fine:.2e} (0.025); without {off_coarse:.2e}, {off_fine:.2e}; "
          f"nodes moved up to {moved:.3f}")
    assert moved > 0.05
    assert fine < coarse and fine < 6e-3
    assert off_fine > 4.0 * fine and off_fine > 0.9 * off_coarse


def test_geometric_conservation_a_uniform_flow_stays_uniform_on_any_mesh_motion():

    """The geometric conservation law of the scheme: a uniform flow U (imposed on the whole boundary) gives zero residual for any mesh velocity,
    so it stays exactly U with zero pressure while the interior nodes move at random speeds and the elements deform."""

    mesh = square(8)
    model = Model(name='gcl', dim=2, mesh=mesh, mat=material('X', miu=0.01, rho=1.0), psc=ff)
    flow = model.physics
    flow.setInertia(True)
    U = (0.4, -0.25)
    flow.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: True), U)
    flow.initField('u', U)
    model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    ref = np.array(mesh.coords[:, :2])
    inside = (ref > 1e-9).all(axis=1) & (ref < 1 - 1e-9).all(axis=1)
    rng = np.random.default_rng(1)

    def motion(t, xy):
        new = ref.copy()
        new[inside] += rng.uniform(-0.04, 0.04, (inside.sum(), 2))                  # a different random mesh at every step: speeds ~ 1
        return new

    run = ale_march(model, motion, 0.05, 5)
    du = np.abs(run['fields']['u'] - np.array(U)).max()
    dp = np.abs(run['fields']['p']).max()
    print(f"   uniform flow, random mesh motion: |u - U| {du:.1e}, |p| {dp:.1e}")
    assert du < 1e-10 and dp < 1e-8


def test_compiled_and_numpy_paths_agree_on_a_deforming_mesh():

    """A mesh velocity that varies from node to node: the compiled kernel (automatic tangent) and the numpy reference give the same steps."""

    from Source.Physics.FluidFlow import FlowTerm
    results = []
    for compiled in (True, False):
        FlowTerm.compiled = compiled
        try:
            model, mesh = cavity(8, 1.0)
            ref = np.array(mesh.coords[:, :2])
            inside = (ref > 1e-9).all(axis=1) & (ref < 1 - 1e-9).all(axis=1)

            def motion(t, xy):
                new = ref.copy()
                new[inside] += 0.03 * np.c_[np.sin(3 * t + 5 * ref[inside, 1]), np.cos(2 * t + 4 * ref[inside, 0])]
                return new

            results.append(ale_march(model, motion, 0.05, 4))
        finally:
            FlowTerm.compiled = True
    du = np.abs(results[0]['fields']['u'] - results[1]['fields']['u']).max()
    dp = np.abs(results[0]['fields']['p'] - results[1]['fields']['p']).max()
    print(f"   compiled against numpy on a deforming mesh: |du| {du:.1e}, |dp| {dp:.1e}")
    assert du < 1e-8 and dp < 1e-7


def warm_cavity(n, frame=(0.0, 0.0), k=0.01):

    """The lid-driven cavity (Re = 100) with a temperature carried by the flow, hot wall on the left (T = 1) and cold on the right (T = 0), seen from a
    frame that moves with `frame`: heat in the energy equation with SUPG, the velocity of the flow as the convecting one."""

    mesh = square(n)
    model = Model(name='warm', dim=2, mesh=mesh, mat=material('X', miu=0.01, rho=1.0, Cp=1.0, k=k), psc=[ff, ht])
    flow, heat = model.physics.fluid, model.physics.heat
    flow.setInertia(True)
    model.physics.setVelocity('u')
    model.physics.setStabilization('SUPG')
    v = np.asarray(frame, dtype=float)
    flow.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: x < 1e-9 or x > 1 - 1e-9 or y < 1e-9), tuple(v))
    flow.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: y > 1 - 1e-9), tuple(v + [1.0, 0.0]))
    heat.addBC_TemperatureEdges(mesh.boundary_edges(lambda x, y: x < 1e-9), 1.0)
    heat.addBC_TemperatureEdges(mesh.boundary_edges(lambda x, y: x > 1 - 1e-9), 0.0)
    flow.initField('u', tuple(v))
    model.physics.initField('T', 0.5)
    model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    return model, mesh


def without_mesh_velocity(run):

    """Runs run() with Model.moveNodes dropping dt: the mesh moves but nothing carries its velocity to the convection."""

    original = Model.moveNodes
    Model.moveNodes = lambda self, xy, dt=None: original(self, xy, None)
    try:
        return run()
    finally:
        Model.moveNodes = original


def test_heat_is_carried_relative_to_the_mesh():

    """Galilean invariance of the temperature: the warm cavity seen from a frame that translates gives the same T at every step (and u - V the
    fixed velocity), with the compiled and the numpy convection; the temperature is far from uniform, so the comparison means something;
    without the mesh velocity it fails."""

    V = np.array([0.7, -0.3])
    dt, steps, n = 0.05, 6, 8
    for compiled in (True, False):
        FieldConvectionTerm.compiled = compiled
        try:
            run0 = ale_march(warm_cavity(n)[0], lambda t, xy: xy, dt, steps)
            run1 = ale_march(warm_cavity(n, V)[0], lambda t, xy: xy + V * dt, dt, steps)
        finally:
            FieldConvectionTerm.compiled = True
        dT = np.abs(run1['fields']['T'] - run0['fields']['T']).max()
        du = np.abs(run1['fields']['u'] - V - run0['fields']['u']).max()
        print(f"   {'compiled' if compiled else 'numpy'}: |T - T_fixed| {dT:.1e}, |u - V - u_fixed| {du:.1e}, std of T {np.std(run0['fields']['T'][-1]):.2f}")
        assert dT < 1e-8 and du < 1e-8 and np.std(run0['fields']['T'][-1]) > 0.1

    off = without_mesh_velocity(lambda: ale_march(warm_cavity(n, V)[0], lambda t, xy: xy + V * dt, dt, steps))
    dT = np.abs(off['fields']['T'] - run0['fields']['T']).max()
    print(f"   without w: |T - T_fixed| {dT:.2e}")
    assert dT > 1e-2


def test_a_convection_with_a_given_velocity_refuses_a_moving_mesh():

    """A convection by a velocity that is not a field of the model has no mesh velocity to use: it fails instead of giving a wrong solution."""

    mesh = square(4)
    model = Model(name='given', dim=2, mesh=mesh, mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=ht)
    model.physics.setVelocity((1.0, 0.0))
    model.physics.addBC_TemperatureEdges(mesh.boundary_edges(lambda x, y: x < 1e-9), 1.0)
    model.moveNodes(np.array(mesh.coords[:, :2]) * 1.01, dt=0.1)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear)
    try:
        model.solve()
    except NotImplementedError as e:
        assert 'ALE' in str(e)
    else:
        raise AssertionError("a convection with a given velocity ran on a moving mesh")


def viscoelastic_cavity(frame, n=6, alpha=0.2):

    """The lid-driven cavity of a Giesekus fluid (Wi = 0.5, quadratic mesh: Taylor-Hood) started from rest, seen from a frame that moves with `frame`.
    Closed on all sides, so the conformation needs no boundary condition."""

    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (n, n), ElementType.quadrilateral, order=2)
    model = Model(name='viscoelastic cavity', dim=2, mesh=mesh, mat=material('X', miu=0.5, rho=1.0), psc=[ff, ve])
    flow, polymer = model.physics.fluid, model.physics.viscoelastic
    flow.setInertia(True)
    polymer.setModes([(0.5, 0.5, alpha)])
    v = np.asarray(frame, dtype=float)
    flow.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: x < 1e-9 or x > 1 - 1e-9 or y < 1e-9), tuple(v))
    flow.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: y > 1 - 1e-9), tuple(v + [1.0, 0.0]))
    flow.initField('u', tuple(v))
    model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    return model, mesh


def test_the_conformation_is_carried_relative_to_the_mesh():

    """Galilean invariance of the viscoelastic flow: the start-up of the Giesekus cavity seen from a frame that translates gives the same
    conformation b, pressure and u - V as the fixed frame at every step (the conformation is convected at u - w and the hoop strain and the stress
    keep the velocity of the fluid); without the mesh velocity it does not."""

    V = np.array([0.7, -0.3])
    dt, steps = 0.1, 4
    run0 = ale_march(viscoelastic_cavity((0.0, 0.0))[0], lambda t, xy: xy, dt, steps)
    run1 = ale_march(viscoelastic_cavity(V)[0], lambda t, xy: xy + V * dt, dt, steps)
    names = [name for name in run0['fields'] if name.startswith('b')]
    db = max(np.abs(run1['fields'][name] - run0['fields'][name]).max() for name in names)
    du = np.abs(run1['fields']['u'] - V - run0['fields']['u']).max()
    dp = np.abs(run1['fields']['p'] - run0['fields']['p']).max()
    change = np.abs(run0['fields'][names[0]][-1] - run0['fields'][names[0]][0]).max()
    print(f"   viscoelastic: |b - b_fixed| {db:.1e}, |u - V - u_fixed| {du:.1e}, |p - p_fixed| {dp:.1e}; b has changed by {change:.2f}")
    assert change > 0.5 and db < 1e-8 and du < 1e-8 and dp < 1e-7

    off = without_mesh_velocity(lambda: ale_march(viscoelastic_cavity(V)[0], lambda t, xy: xy + V * dt, dt, steps))
    db = max(np.abs(off['fields'][name] - run0['fields'][name]).max() for name in names)
    print(f"   without w: |b - b_fixed| {db:.2e}")
    assert db > 1e-2


def test_the_mesh_velocity_comes_from_the_move_and_is_cleared():

    mesh = square(3)
    model = Model(name='w', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=1.0), psc=ff)
    xy = np.array(mesh.coords[:, :2])
    assert model.mesh_velocity is None
    model.moveNodes(xy + [0.2, 0.0], dt=0.1)
    assert np.allclose(model.mesh_velocity, [2.0, 0.0])
    model.moveNodes(xy)                                                             # a steady move: no mesh velocity
    assert model.mesh_velocity is None
    try:
        model.moveNodes(xy, dt=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("dt = 0 accepted")


if __name__ == "__main__":
    tests = [test_the_mesh_velocity_comes_from_the_move_and_is_cleared, test_geometric_conservation_a_uniform_flow_stays_uniform_on_any_mesh_motion, test_a_mesh_that_moves_like_a_rigid_body_does_not_change_the_flow,
             test_without_the_mesh_velocity_the_translation_changes_the_flow, test_compiled_and_numpy_paths_agree_on_a_deforming_mesh,
             test_heat_is_carried_relative_to_the_mesh, test_a_convection_with_a_given_velocity_refuses_a_moving_mesh,
             test_the_conformation_is_carried_relative_to_the_mesh, test_deforming_mesh_gives_the_exact_vortex]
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
