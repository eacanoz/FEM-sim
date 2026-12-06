"""Rigid parts that move through a fixed mesh (Source/Physics/MovingBody.py, Source/Pre_processing/Shapes.py): Couette between a rotating immersed
cylinder and a fixed wall (velocity and torque against the exact solution), self-wiping twin-screw profiles, a turned part against the same
geometry already turned, the transient march and the quasi-steady sweep, a 3D rotor and helical screw.

Run from the project root:  python Test/test_moving_body.py
"""

import logging
import os
import sys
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
from Source.Physics.MovingBody import MovingBody, RigidMotion, body_loads, quasi_steady_sweep
from Source.enums import ElementType, StudyType, ProblemType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)

R1, R2, OMEGA, MU = 0.5, 1.0, 1.0, 2.0


def disk(size, R=1.0, order=1):

    """Unstructured triangles in the disk of radius R (no line at the immersed part)."""

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.occ.addDisk(0, 0, 0, R, R)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size)
        gmsh.model.mesh.generate(2)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()


def tank(mesh, body, rho=0.0, study=StudyType.steady_state):
    model = Model(name='tank', dim=mesh.PD, mesh=mesh, mat=material('X', miu=MU, rho=rho), psc=ff)
    flow = model.physics
    flow.addBC_NoSlipEdges(mesh.boundary_edges() if mesh.PD == 2 else mesh.boundary_faces())
    flow.addMovingBody(body)
    kind = ProblemType.nonlinear if study == StudyType.transient else None
    model.solverConfiguration(Study=study, Type=kind, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    return model, flow


def couette(size, order=1):

    mesh = disk(size, order=order)
    body = MovingBody(Shapes.circle(R1), RigidMotion((0.0, 0.0), omega=OMEGA))
    model, flow = tank(mesh, body)
    model.solve()
    xy = np.array(mesh.coords[:, :2])
    r = np.hypot(*xy.T)
    u = np.array(flow.var['u'].values).reshape(len(r), 2)
    u_theta = (-xy[:, 1] * u[:, 0] + xy[:, 0] * u[:, 1]) / np.maximum(r, 1e-12)
    A = OMEGA * R1 ** 2 / (R1 ** 2 - R2 ** 2)
    exact = np.where(r < R1, OMEGA * r, A * r - A * R2 ** 2 / np.maximum(r, 1e-12))
    gap = r > R1 + 2 * size
    error = np.abs(u_theta - exact)[gap].max() / (OMEGA * R1)
    inside = np.abs(u_theta - exact)[r < R1 - 2 * size].max() / (OMEGA * R1)
    torque = body_loads(model, body)['torque']
    exact_torque = -4.0 * np.pi * MU * OMEGA * R1 ** 2 * R2 ** 2 / (R2 ** 2 - R1 ** 2)
    return error, inside, torque / exact_torque - 1.0


def test_couette_between_an_immersed_rotor_and_the_wall():

    """A disk of radius 0.5 turning inside a fixed wall of radius 1, on a mesh that does not see the disk: the velocity in the gap and the torque
    converge to u = A r + B / r and T = -4 pi mu omega R1^2 R2^2 / (R2^2 - R1^2) at first order; inside, the rigid rotation."""

    e1, i1, t1 = couette(0.05)
    e2, i2, t2 = couette(0.025)
    print(f"    P1: gap error {e1:.3%} -> {e2:.3%}, torque {t1:+.2%} -> {t2:+.2%}, inside {i2:.1e}")
    assert e1 < 0.03 and e2 < 0.02 and e2 < e1, (e1, e2)
    assert abs(t1) < 0.03 and abs(t2) < 0.015 and abs(t2) < abs(t1), (t1, t2)
    assert i2 < 1e-3, i2
    e3, i3, t3 = couette(0.05, order=2)
    print(f"    Taylor-Hood: gap error {e3:.3%}, torque {t3:+.2%}")
    assert e3 < 0.02 and abs(t3) < 0.02, (e3, t3)


def test_twin_screw_profiles_are_self_wiping():

    """Booy profiles of 1, 2 and 3 flights on the axes 0 and C, turning together: at every angle the contour of one touches the other and never
    enters it (the level function of the other on its contour is >= 0 with a minimum of 0)."""

    R = 1.0
    th = np.linspace(-np.pi, np.pi, 4001)
    for n, ratio in ((1, 1.2), (2, 1.6), (3, 1.9)):
        C = ratio * R
        other = Shapes.booy_profile(n, C, R, (C, 0.0))
        mA = RigidMotion((0.0, 0.0), omega=1.0)
        mB = RigidMotion((C, 0.0), omega=1.0, angle0=Shapes.twin_screw_offset(n))
        r = Shapes.booy_radius(th, n, C, R)
        contour = np.stack([r * np.cos(th), r * np.sin(th)], axis=-1)
        for t in np.linspace(0.0, 2.0 * np.pi / n, 9):
            phi = other(mB.to_reference(mA.from_reference(contour, t), t))
            assert phi.min() > -1e-9, (n, t, phi.min())
            assert phi.min() < 2e-3, (n, t, phi.min())
    try:
        Shapes.booy_angles(2, 1.3, 1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("a two-flight profile with C/R = 1.3 accepted (it has no tip)")


def test_a_turned_part_is_the_same_geometry_already_turned():

    """A plate turned to 0.7 rad by the motion (steady solve at moving_time = 0.7) and a polygon with the corners already turned, at rest in
    its place with the same rigid velocity: the same flow."""

    mesh = disk(0.08)
    lower, upper = np.array([-0.45, -0.08]), np.array([0.45, 0.08])
    plate = MovingBody(Shapes.box(lower, upper), RigidMotion((0.0, 0.0), omega=OMEGA))
    model, flow = tank(mesh, plate)
    flow.moving_time = 0.7
    model.solve()
    u1 = np.array(flow.var['u'].values)
    corners = np.array([[lower[0], lower[1]], [upper[0], lower[1]], [upper[0], upper[1]], [lower[0], upper[1]]])
    c, s = np.cos(0.7), np.sin(0.7)
    turned = MovingBody(Shapes.polygon(corners @ np.array([[c, s], [-s, c]])), RigidMotion((0.0, 0.0), omega=OMEGA))
    model2, flow2 = tank(mesh, turned)
    model2.solve()
    u2 = np.array(flow2.var['u'].values)
    assert np.abs(u1 - u2).max() < 1e-8 * np.abs(u1).max(), np.abs(u1 - u2).max()
    assert np.abs(u1).max() > 0.1


def test_the_transient_march_moves_the_part_with_the_step():

    """Nearly creeping flow (rho h^2 / mu much below the step): after a transient march to t = 0.5 the flow is the steady one of the plate at
    0.5 rad, and differs from the one at 0 rad (System.set_time moves the part with the time of the step)."""

    mesh = disk(0.1)
    plate = MovingBody(Shapes.box((-0.45, -0.08), (0.45, 0.08)), RigidMotion((0.0, 0.0), omega=OMEGA))
    model, flow = tank(mesh, plate, rho=1e-3, study=StudyType.transient)
    model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO,
                              totalTime=0.5, timeStep=0.1, timeScheme='BDF2')
    model.solve()
    u_march = np.array(flow.var['u'].values)

    steady, sflow = tank(mesh, MovingBody(Shapes.box((-0.45, -0.08), (0.45, 0.08)), RigidMotion((0.0, 0.0), omega=OMEGA)))
    sflow.moving_time = 0.5
    steady.solve()
    u_end = np.array(sflow.var['u'].values)
    sflow.moving_time = 0.0
    steady.solve()
    u_start = np.array(sflow.var['u'].values)
    scale = np.abs(u_end).max()
    assert np.abs(u_march - u_end).max() < 0.02 * scale, np.abs(u_march - u_end).max() / scale
    assert np.abs(u_march - u_start).max() > 0.3 * scale


def test_quasi_steady_sweep_of_a_two_blade_impeller():

    """A two-blade impeller in a round tank, swept over half a turn: the torque resists the rotation, repeats after half a turn (two blades) to the
    asymmetry of the mesh, and the fields come one per position."""

    mesh = disk(0.06)
    rotor = MovingBody(Shapes.impeller(2, 0.6, 0.12, hub_radius=0.1), RigidMotion((0.0, 0.0), omega=OMEGA))
    model, flow = tank(mesh, rotor)
    times = np.linspace(0.0, np.pi, 5)
    sweep = quasi_steady_sweep(model, times)
    torques = np.array([loads[0]['torque'] for loads in sweep['loads']])
    assert sweep['fields']['u'].shape[0] == len(times)
    assert np.all(torques < 0.0), torques
    assert abs(torques[-1] / torques[0] - 1.0) < 0.05, torques
    assert flow.moving_time == 0.0


def test_a_rotor_and_a_helical_screw_in_3d():

    """3D: a cylinder turning about z in a closed box holds the rigid velocity omega x r inside and feels a resisting torque about z; the helical
    screw of an eccentric disk is the disk turned by 2 pi z / pitch."""

    mesh = Mesh()
    mesh.generate3DMesh((2.0, 2.0, 1.0), (10, 10, 5), ElementType.hexahedron, origin=(-1.0, -1.0, 0.0))
    rotor = MovingBody(Shapes.cylinder(0.5, axis=2), RigidMotion((0.0, 0.0, 0.5), omega=OMEGA, axis=(0.0, 0.0, 1.0)))
    model, flow = tank(mesh, rotor)
    model.solve()
    xyz = np.array(mesh.coords[:, :3])
    u = np.array(flow.var['u'].values).reshape(len(xyz), 3)
    inside = (np.hypot(xyz[:, 0], xyz[:, 1]) < 0.3) & (np.abs(xyz[:, 2] - 0.5) < 0.25)      # away from the walls z = 0 and z = 1
    rigid = OMEGA * np.stack([-xyz[:, 1], xyz[:, 0], 0.0 * xyz[:, 0]], axis=-1)
    # 5 elements in z and a rotor that touches the walls without slip: the drag of the walls leaves a few % (a wrong axis or sign, 100 %)
    assert np.abs(u[inside] - rigid[inside]).max() < 0.1 * OMEGA * 0.3, np.abs(u[inside] - rigid[inside]).max()
    loads = body_loads(model, rotor)
    assert loads['torque'][2] < 0.0 and abs(loads['torque'][2]) > 10 * np.abs(loads['torque'][:2]).max(), loads['torque']

    screw = Shapes.helical(Shapes.circle(0.3, (0.4, 0.0)), pitch=2.0)
    for z in (0.0, 0.5, 1.0):
        a = 2.0 * np.pi * z / 2.0
        centre = np.array([0.4 * np.cos(a), 0.4 * np.sin(a), z])
        assert screw.inside(centre) and not screw.inside(np.array([-centre[0], -centre[1], z]))


def twin_screw_section(size, order, pspg_bodies=True):

    """Two-flight Booy screws (C = 32, R = 19, clearance 1, barrel 20 mm) at angle 0, mu = 1000, 60 rpm: the power of the torques and the work
    of the pressure on the compression, -integral p div u."""

    R, C, RB = 19e-3, 32e-3, 20e-3
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        occ.fuse([(2, occ.addDisk(0, 0, 0, RB, RB))], [(2, occ.addDisk(C, 0, 0, RB, RB))])
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size)
        gmsh.model.mesh.generate(2)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        mesh = Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()
    model = Model(name='doble husillo', dim=2, mesh=mesh, mat=material('X', miu=1000.0), psc=ff)
    flow = model.physics
    flow.pspg_bodies = pspg_bodies
    flow.addBC_NoSlipEdges(mesh.boundary_edges())
    bodies = [flow.addMovingBody(MovingBody(Shapes.booy_profile(2, C, R, c, clearance=1e-3), RigidMotion(c, omega=2 * np.pi, angle0=a)))
              for c, a in (((0.0, 0.0), 0.0), ((C, 0.0), Shapes.twin_screw_offset(2)))]
    model.solverConfiguration(Study=StudyType.steady_state, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    model.solve()
    disc = model.geometry
    fields = model.layout.split(np.array(model._state()))
    U = np.asarray(fields['u'])[disc.conn]
    G = np.matmul(U.transpose(0, 2, 1)[:, None], disc.B)
    P = np.asarray(fields['p'])[disc.conn] @ disc.N.T
    work = -float(np.sum(disc.detJw * P * np.trace(G, axis1=-2, axis2=-1)))
    power = -sum(body_loads(model, b)['torque'] for b in bodies) * 2 * np.pi
    return power, work


def test_pspg_keeps_the_flow_incompressible_inside_the_parts():

    """Equal order with PSPG in a twin-screw section, where the pressure is large. Without the penalty in the residual of PSPG, the residual is
    grad p inside the parts and the flow compresses there: the work of the pressure is 40 % of the power and grows with refinement, and the power
    is less than half of the Taylor-Hood one. With the penalty in the residual and the reaction in tau, that work falls with h like the usual
    compression of PSPG (33 % and 18 % of the power with 1 and 0.7 mm: the pressures are high, the crests seal 1 mm gaps with one element),
    and the power is that of Taylor-Hood on the same mesh within 10 %."""

    reference, none = twin_screw_section(1.0e-3, 2)
    off = [twin_screw_section(h, 1, pspg_bodies=False) for h in (1.0e-3, 0.7e-3)]
    on = [twin_screw_section(h, 1) for h in (1.0e-3, 0.7e-3)]
    print(f"    Taylor-Hood: power {reference:.0f} W/m, pressure work {none / reference:.1e}")
    print("    P1 without the parts in PSPG: " + ", ".join(f"{p:.0f} W/m ({w / p:.0%})" for p, w in off))
    print("    P1 with them: " + ", ".join(f"{p:.0f} W/m ({w / p:.0%})" for p, w in on))
    assert abs(none) < 1e-8 * reference
    assert all(w / p > 0.3 for p, w in off) and off[0][0] < 0.5 * reference
    assert on[1][1] / on[1][0] < 0.7 * on[0][1] / on[0][0] and on[1][1] / on[1][0] < 0.22
    assert abs(on[0][0] / reference - 1.0) < 0.1, (on[0][0], reference)


def test_refusals():

    """An axisymmetric part may not turn; a shape and a motion of different dimensions are refused; omega(t) needs its integral."""

    try:
        MovingBody(Shapes.circle(0.2), RigidMotion((0.0, 0.0, 0.0)))
    except ValueError:
        pass
    else:
        raise AssertionError("2D shape with a 3D motion accepted")
    try:
        RigidMotion((0.0, 0.0), omega=lambda t: t)
    except ValueError:
        pass
    else:
        raise AssertionError("omega(t) without angle(t) accepted")
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (4, 4), ElementType.quadrilateral)
    model = Model(name='axi', dim=2, mesh=mesh, mat=material('X', miu=1.0), psc=ff, axisymmetric=True)
    model.physics.addMovingBody(MovingBody(Shapes.circle(0.2), RigidMotion((0.0, 0.5), omega=1.0)))
    model.solverConfiguration(Study=StudyType.steady_state, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    try:
        model.solve()
    except ValueError:
        pass
    else:
        raise AssertionError("a turning part accepted in axisymmetry")


if __name__ == "__main__":
    tests = [test_couette_between_an_immersed_rotor_and_the_wall, test_twin_screw_profiles_are_self_wiping,
             test_a_turned_part_is_the_same_geometry_already_turned, test_the_transient_march_moves_the_part_with_the_step,
             test_quasi_steady_sweep_of_a_two_blade_impeller, test_a_rotor_and_a_helical_screw_in_3d, test_pspg_keeps_the_flow_incompressible_inside_the_parts, test_refusals]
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
