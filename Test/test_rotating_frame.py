"""Rotating reference frame with inertia (Source/Physics/RotatingFrame.py, ff.addRotatingFrame): solid-body rotation, Couette between cylinders
in the inertial frame, with the edge of an MRF zone in the gap and in a frame over the whole domain (SRF), a manufactured solution with the
Coriolis and centrifugal terms, an impeller at rest in the frame (immersed, D1) against the same impeller meshed, the power correlations of
unbaffled tanks, and the refusals.

Run from the project root:  python Test/test_rotating_frame.py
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
from Source.Physics.MovingBody import body_loads
from Source.Physics.RotatingFrame import nagata_power_number, kamei_power_number
from Source.enums import ElementType, StudyType, ProblemType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)

R1, R2, OMEGA = 0.5, 1.0, 1.0


def gmsh_mesh(build, size, order=1):

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        build(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size)
        gmsh.model.mesh.generate(2)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()


def disk(size, R=1.0):
    return gmsh_mesh(lambda occ: occ.addDisk(0, 0, 0, R, R), size)


def annulus(size, hole=None):

    def build(occ):
        outer = occ.addDisk(0, 0, 0, R2, R2)
        occ.cut([(2, outer)], [(2, hole(occ) if hole else occ.addDisk(0, 0, 0, R1, R1))])

    return gmsh_mesh(build, size)


def flow_model(mesh, mu, rho=1.0):

    model = Model(name='frame', dim=2, mesh=mesh, mat=material('X', miu=mu, rho=rho), psc=ff)
    flow = model.physics
    flow.setInertia(True)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    return model, flow


def polar(mesh, flow):

    xy = np.array(mesh.coords[:, :2])
    r = np.hypot(*xy.T)
    u = np.array(flow.var['u'].values).reshape(-1, 2)
    return xy, r, (-xy[:, 1] * u[:, 0] + xy[:, 0] * u[:, 1]) / np.maximum(r, 1e-12), (xy[:, 0] * u[:, 0] + xy[:, 1] * u[:, 1]) / np.maximum(r, 1e-12)


def test_solid_body_rotation():

    """A closed disk whose wall turns at omega, solved in the frame of the wall (SRF): the fluid turns with it, u = omega x r, and the pressure is
    the paraboloid rho omega^2 r^2 / 2 that balances the centrifugal force. The velocity is linear, but the pressure is not (P1 cannot hold
    it), so both carry a discretization error of second order, the same as in the inertial frame."""

    errors = []
    for size in (0.08, 0.04):
        mesh = disk(size)
        model, flow = flow_model(mesh, mu=0.01)
        frame = flow.addRotatingFrame(OMEGA, (0.0, 0.0))
        flow.addBC_VelocityEdges(mesh.boundary_edges(), frame.wall_velocity)
        model.solve()
        _, r, u_t, u_r = polar(mesh, flow)
        p = np.array(flow.var['p'].values)
        exact = 0.5 * OMEGA ** 2 * r ** 2
        dp = (p - exact) - np.mean(p - exact)
        rel = np.abs(frame.relative_velocity(model)).max() / OMEGA
        assert abs(rel - max(np.abs(u_t - OMEGA * r).max(), np.abs(u_r).max())) < 0.5 * rel + 1e-14
        errors.append((rel, np.abs(dp).max() / 0.5))
    (u1, p1), (u2, p2) = errors
    print(f"    relative velocity {u1:.1e} -> {u2:.1e}, pressure error {p1:.1e} -> {p2:.1e} of rho omega^2 R^2 / 2")
    assert u1 < 1e-3 and p1 < 2e-3, (u1, p1)
    assert u1 / u2 > 3.0 and p1 / p2 > 2.5, (u1 / u2, p1 / p2)


def couette(size, mode, mu=0.01):

    """Taylor-Couette at Re = omega R1 (R2 - R1) / nu = 50: the inner wall turns, the outer is fixed. mode: 'inertial', 'mrf' (zone r < 0.75,
    its edge in the middle of the gap) or 'srf' (the whole domain)."""

    mesh = annulus(size)
    model, flow = flow_model(mesh, mu)
    inner = mesh.boundary_edges(lambda x, y: np.hypot(x, y) < 0.75)
    flow.addBC_NoSlipEdges(mesh.boundary_edges(lambda x, y: np.hypot(x, y) > 0.75))
    flow.addBC_VelocityEdges(inner, lambda x, y: [-OMEGA * y, OMEGA * x])
    if mode == 'mrf':
        frame = flow.addRotatingFrame(OMEGA, (0.0, 0.0), region=Shapes.circle(0.75))
        assert 0 < frame.nodal_mask(mesh).sum() < mesh.getNoN()
    elif mode == 'srf':
        flow.addRotatingFrame(OMEGA, (0.0, 0.0))
    model.solve()

    _, r, u_t, u_r = polar(mesh, flow)
    A = -OMEGA * R1 ** 2 / (R2 ** 2 - R1 ** 2)
    B = OMEGA * R1 ** 2 * R2 ** 2 / (R2 ** 2 - R1 ** 2)
    error = max(np.abs(u_t - (A * r + B / r)).max(), np.abs(u_r).max()) / (OMEGA * R1)
    p_exact = A ** 2 * r ** 2 / 2 + 2 * A * B * np.log(r) - B ** 2 / (2 * r ** 2)          # rho integral of u_theta^2 / r
    dp = np.array(flow.var['p'].values) - p_exact
    p_error = np.abs(dp - dp.mean()).max() / np.ptp(p_exact)
    torque = flow.boundaryTorque(inner, (0.0, 0.0))
    exact_torque = -4.0 * np.pi * mu * OMEGA * R1 ** 2 * R2 ** 2 / (R2 ** 2 - R1 ** 2)
    return error, p_error, torque / exact_torque - 1.0


def test_couette_is_the_same_in_every_frame():

    """Circular Couette is steady in the inertial frame and in any frame that turns about its axis: the inertial solution, an MRF zone whose
    edge cuts the gap and SRF give the exact velocity, pressure and torque, with the same error, falling at second order. Without
    rho omega x u (or with a wrong sign) the frame solutions would not be circular."""

    results = {}
    for size in (0.05, 0.025):
        for mode in ('inertial', 'mrf', 'srf'):
            results[size, mode] = couette(size, mode)
    for mode in ('inertial', 'mrf', 'srf'):
        (e1, p1, t1), (e2, p2, t2) = results[0.05, mode], results[0.025, mode]
        print(f"    {mode:8s}: velocity {e1:.1e} -> {e2:.1e}, pressure {p1:.1e} -> {p2:.1e}, torque {t1:+.1e} -> {t2:+.1e}")
        assert e1 < 3e-3 and e2 < 8e-4 and e1 / e2 > 3.0, (mode, e1, e2)
        assert p1 < 0.03 and p2 < 0.01 and p1 / p2 > 2.2, (mode, p1, p2)
        assert abs(t1) < 2e-3 and abs(t2) < 4e-4, (mode, t1, t2)


def manufactured(n, order, omega, center=(0.3, -0.2), mu=0.05):

    """Square [0, 1]^2 in a frame turning at omega about `center` (outside the square's centre, so u_f is not small), with the forcing of
    u = (sin pi x cos pi y, -cos pi x sin pi y), p = cos pi x sin pi y in the frame equations."""

    pi = np.pi

    def exact(x, y):
        u, v = np.sin(pi * x) * np.cos(pi * y), -np.cos(pi * x) * np.sin(pi * y)
        grad = (pi * np.cos(pi * x) * np.cos(pi * y), -pi * np.sin(pi * x) * np.sin(pi * y),
                pi * np.sin(pi * x) * np.sin(pi * y), -pi * np.cos(pi * x) * np.cos(pi * y))
        p = np.cos(pi * x) * np.sin(pi * y)
        return u, v, grad, p, (-pi * np.sin(pi * x) * np.sin(pi * y), pi * np.cos(pi * x) * np.cos(pi * y))

    def force(x, y):
        u, v, (ux, uy, vx, vy), _, (px, py) = exact(x, y)
        cx, cy = u + omega * (y - center[1]), v - omega * (x - center[0])          # u - Omega x (x - c)
        return (cx * ux + cy * uy - omega * v + mu * 2 * pi ** 2 * u + px,
                cx * vx + cy * vy + omega * u + mu * 2 * pi ** 2 * v + py)

    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (n, n), ElementType.triangle, order=order)
    model, flow = flow_model(mesh, mu)
    flow.addBC_VelocityEdges(mesh.boundary_edges(), lambda x, y: list(exact(x, y)[:2]))
    flow.setBodyForce(force)
    if omega:
        flow.addRotatingFrame(omega, center)
    model.solve()
    xy = np.array(mesh.coords[:, :2])
    u, v, _, p, _ = exact(xy[:, 0], xy[:, 1])
    U = np.array(flow.var['u'].values).reshape(-1, 2)
    dp = np.array(flow.var['p'].values) - p
    return np.abs(U - np.stack([u, v], axis=-1)).max(), np.abs(dp - dp.mean()).max()


def test_manufactured_solution_in_a_rotating_frame():

    """The convection with u - Omega x r and rho Omega x u, with their tangent (Newton converges) and their place in PSPG and SUPG: the errors
    fall at the rates of the inertial flow, P1 second order in u, Taylor-Hood fourth in u and second in p at the nodes."""

    for order, rates in ((1, (1.8, 1.1)), (2, (3.3, 1.8))):
        (e1, p1), (e2, p2) = manufactured(12, order, 2.0), manufactured(24, order, 2.0)
        ru, rp = np.log2(e1 / e2), np.log2(p1 / p2)
        print(f"    order {order}: velocity {e1:.1e} -> {e2:.1e} (rate {ru:.2f}), pressure {p1:.1e} -> {p2:.1e} (rate {rp:.2f})")
        assert ru > rates[0] and rp > rates[1], (order, ru, rp)
        e0, _ = manufactured(24, order, 0.0)
        assert e2 < 1.6 * e0, (e2, e0)                     # the frame costs no accuracy


def impeller_torque(size, immersed, mu=0.02):

    """Two-blade impeller (blades 0.3 x 0.08) in a round tank of radius 1 turning at omega, SRF, Re = omega 0.3^2 / nu = 4.5: meshed (wall
    velocity omega x r) or immersed (frame.body, at rest in the frame, on a mesh of the whole disk)."""

    blade = Shapes.box((-0.3, -0.04), (0.3, 0.04))
    if immersed:
        mesh = disk(size)
    else:
        mesh = annulus(size, hole=lambda occ: occ.addRectangle(-0.3, -0.04, 0, 0.6, 0.08))
    model, flow = flow_model(mesh, mu)
    frame = flow.addRotatingFrame(OMEGA, (0.0, 0.0))
    flow.addBC_NoSlipEdges(mesh.boundary_edges(lambda x, y: np.hypot(x, y) > 0.9))
    if immersed:
        body = flow.addMovingBody(frame.body(blade))
        model.solve()
        return body_loads(model, body)['torque']
    edges = mesh.boundary_edges(lambda x, y: np.hypot(x, y) < 0.9)
    flow.addBC_VelocityEdges(edges, frame.wall_velocity)
    model.solve()
    return flow.boundaryTorque(edges, (0.0, 0.0))


def test_an_immersed_impeller_at_rest_in_the_frame():

    """An impeller that is not meshed (a part of D1 at rest in the frame, velocity omega x r) gives the torque of the same impeller meshed, within
    the first-order error of the penalization, and closer on the finer mesh."""

    meshed = impeller_torque(0.02, immersed=False)
    t1, t2 = impeller_torque(0.04, immersed=True), impeller_torque(0.02, immersed=True)
    d1, d2 = t1 / meshed - 1.0, t2 / meshed - 1.0
    print(f"    torque meshed {meshed:.4e}; immersed h = 0.04: {d1:+.2%}, h = 0.02: {d2:+.2%}")
    assert meshed < 0.0
    assert abs(d2) < 0.06 and abs(d2) < abs(d1), (d1, d2)


def test_power_correlations_of_unbaffled_tanks():

    """Nagata (1956) and Kamei et al. (1995, 1996), transcribed from the tables of Kato and coworkers: their laminar constants Np Re agree
    within 10 % for usual paddles and they stay within 35 % up to turbulent flow (two independent fits of the same kind of data)."""

    for b in (0.1, 0.2, 0.3):
        for d in (0.4, 0.5, 0.6):
            Re = np.array([0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5])
            n, k = nagata_power_number(Re, d, 1.0, b), kamei_power_number(Re, d, 1.0, b)
            assert np.all(np.abs(k / n - 1.0)[:3] < 0.1), (b, d, k / n)
            assert np.all(np.abs(k / n - 1.0) < 0.35), (b, d, k / n)
    print(f"    laminar Np Re of a paddle d/T = 0.5, b/T = 0.2: Nagata {0.1 * float(nagata_power_number(0.1, 0.5, 1.0, 0.2)):.1f}, "
          f"Kamei {0.1 * float(kamei_power_number(0.1, 0.5, 1.0, 0.2)):.1f}")


def test_power_number_of_a_paddle_in_an_unbaffled_tank():

    """3D tank (T = H = 1, flat two-blade paddle d = 0.5, b = 0.2 at mid height on a shaft from the surface, flat surface), SRF with Taylor-Hood
    tetrahedra, Re = rho N d^2 / mu = 1: the power number of the torque falls between the correlations of Nagata and Kamei and their spread
    (about 4 %) plus the error of the mesh."""

    from Source.Pre_processing.StirredTank import PaddleTank
    from Source.Physics.RotatingFrame import power_number

    tank = PaddleTank(T=1.0, d=0.5, b=0.2, thickness=0.03, shaft_radius=0.025)
    mesh = tank.mesh(fine=0.03, coarse=0.1, order=2)
    rpm, Re = 60.0, 1.0
    omega = 2.0 * np.pi * rpm / 60.0
    model = Model(name='tank', dim=3, mesh=mesh, mat=material('X', miu=(rpm / 60.0) * tank.d ** 2 / Re, rho=1.0), psc=ff)
    flow = model.physics
    flow.setInertia(True)
    frame = flow.addRotatingFrame(omega, (0.0, 0.0, 0.0))
    flow.addBC_NoSlipEdges(tank.walls(mesh))
    flow.addBC_SymmetryEdges(tank.surface(mesh))
    impeller = tank.impeller(mesh)
    flow.addBC_VelocityEdges(impeller, frame.wall_velocity)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    model.solve()
    torque = flow.boundaryTorque(impeller, (0.0, 0.0, 0.0))
    Np = power_number(-torque[2] * omega, 1.0, rpm, tank.d)
    nagata, kamei = float(nagata_power_number(Re, tank.d, tank.T, tank.b)), float(kamei_power_number(Re, tank.d, tank.T, tank.b))
    print(f"    {mesh.getNoN()} nodes: Np = {Np:.2f} (Nagata {nagata:.2f}, Kamei {kamei:.2f}); transverse torque {np.hypot(*torque[:2]) / abs(torque[2]):.1e}")
    assert 0.97 * nagata < Np < 1.06 * kamei, (Np, nagata, kamei)
    assert np.hypot(*torque[:2]) < 0.01 * abs(torque[2])


def test_refusals():

    mesh = disk(0.2)
    model, flow = flow_model(mesh, mu=1.0)
    flow.addBC_NoSlipEdges(mesh.boundary_edges())
    flow.setInertia(False)
    flow.addRotatingFrame(1.0, (0.0, 0.0))
    try:
        model.solve()
    except ValueError as error:
        assert 'inercia' in str(error)
    else:
        raise AssertionError("rotating frame without inertia accepted")

    model, flow = flow_model(mesh, mu=1.0)
    flow.addBC_NoSlipEdges(mesh.boundary_edges())
    flow.addRotatingFrame(1.0, (0.0, 0.0), region=Shapes.circle(0.6))
    flow.addRotatingFrame(2.0, (0.0, 0.0), region=Shapes.circle(0.4))
    try:
        model.solve()
    except ValueError as error:
        assert 'disjuntas' in str(error)
    else:
        raise AssertionError("overlapping zones accepted")

    try:
        flow.addRotatingFrame(1.0, (0.0, 0.0, 0.0))
    except ValueError:
        pass
    else:
        raise AssertionError("3D frame on a 2D flow accepted")


if __name__ == "__main__":
    tests = [test_solid_body_rotation, test_couette_is_the_same_in_every_frame, test_manufactured_solution_in_a_rotating_frame,
             test_an_immersed_impeller_at_rest_in_the_frame, test_power_correlations_of_unbaffled_tanks,
             test_power_number_of_a_paddle_in_an_unbaffled_tank, test_refusals]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {test.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
