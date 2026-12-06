"""Extruder screws (phase D4, Source/Physics/Extruder.py): periodic boundaries (Model.addPeriodic, System.tie_periodic), the developed channel of
a single screw against Tadmor's flat-channel formula, the leakage over the flight against lubrication and the energy balance, and the crest gap of
a self-wiping screw (immersed, Source/Physics/MovingBody.py) against Reynolds and against a body-fitted solution.

Run from the project root:  python Test/test_extruder.py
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
from Source.Physics.MovingBody import MovingBody, RigidMotion, body_loads
from Source.Physics.Extruder import ScrewChannel, crest_gaps, radial_flux
from Source.Physics.Rheology import PowerLaw
from Source.enums import ElementType, StudyType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)


def _solve(model):
    model.solverConfiguration(Study=StudyType.steady_state, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    model.solve()


def _gmsh(build, order, size=None, fields=None):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        build()
        if size is not None:
            gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        if fields is not None:
            fields()
        gmsh.model.mesh.generate(2)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()


# ----- periodic boundaries -----

def test_periodic_channel_with_a_pressure_jump():

    """Plane Poiseuille flow in a channel that is periodic along x, driven only by the jump of the pressure over one period: exact on Q4 with
    PSPG and on Taylor-Hood (the parabola is in their spaces), second order on linear triangles; the jump is the one given."""

    L, H, MU, DP = 2.0, 1.0, 3.0, 6.0

    def rectangle():
        gmsh.model.occ.addRectangle(0, 0, 0, L, H)
        gmsh.model.occ.synchronize()
        x0 = [c for _, c in gmsh.model.getEntities(1) if abs(gmsh.model.occ.getCenterOfMass(1, c)[0]) < 1e-9]
        x1 = [c for _, c in gmsh.model.getEntities(1) if abs(gmsh.model.occ.getCenterOfMass(1, c)[0] - L) < 1e-9]
        gmsh.model.mesh.setPeriodic(1, x1, x0, [1, 0, 0, L, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])

    errors = {}
    for kind in ('Q4', 'T3', 'T6'):
        if kind == 'Q4':
            mesh = Mesh()
            mesh.generate2DMesh((L, H), (16, 8), ElementType.quadrilateral)
        else:
            mesh = _gmsh(rectangle, 1 if kind == 'T3' else 2, size=0.15)
        model = Model(name='canal periodico', dim=2, mesh=mesh, mat=material('X', miu=MU), psc=ff)
        model.physics.addBC_NoSlipEdges(mesh.boundary_edges(lambda x, y: y < 1e-9 or y > H - 1e-9))
        model.addPeriodic(mesh.boundary_edges(lambda x, y: x > L - 1e-9), shift=(-L, 0.0), jumps={'p': DP})
        _solve(model)
        xy = np.array(mesh.coords)[:, :2]
        u = np.array(model.physics.var['u'].values).reshape(-1, 2)
        p = np.array(model.physics.var['p'].values)
        exact = DP / (2 * MU * L) * xy[:, 1] * (H - xy[:, 1])
        errors[kind] = np.abs(u - np.c_[exact, 0 * exact]).max() / exact.max()
        jump = p[xy[:, 0] < 1e-9].mean() - p[xy[:, 0] > L - 1e-9].mean()
        assert abs(jump - DP) < 1e-9, (kind, jump)
    print(f"    Q4 {errors['Q4']:.1e}, T6 {errors['T6']:.1e}, T3 {errors['T3']:.1e}")
    assert errors['Q4'] < 1e-10 and errors['T6'] < 1e-10 and errors['T3'] < 1e-2, errors


def test_rotational_periodicity_of_a_couette_sector():

    """A 60 degree sector of the flow between a turning inner cylinder and a fixed outer one, periodic by rotation (the velocity turned with
    the sides): the Couette profile, with no radial velocity."""

    R1, R2, W, A = 0.5, 1.0, 2.0, np.pi / 3

    def sector():
        geo = gmsh.model.geo
        c = geo.addPoint(0, 0, 0)
        p = [geo.addPoint(R1, 0, 0), geo.addPoint(R2, 0, 0), geo.addPoint(R2 * np.cos(A), R2 * np.sin(A), 0),
             geo.addPoint(R1 * np.cos(A), R1 * np.sin(A), 0)]
        l1, a1, l2, a2 = geo.addLine(p[0], p[1]), geo.addCircleArc(p[1], c, p[2]), geo.addLine(p[2], p[3]), geo.addCircleArc(p[3], c, p[0])
        geo.addPlaneSurface([geo.addCurveLoop([l1, a1, l2, a2])])
        geo.synchronize()
        ca, sa = np.cos(A), np.sin(A)
        gmsh.model.mesh.setPeriodic(1, [l2], [l1], [ca, -sa, 0, 0, sa, ca, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])

    mesh = _gmsh(sector, 2, size=0.06)
    model = Model(name='sector', dim=2, mesh=mesh, mat=material('X', miu=1.0), psc=ff)
    flow = model.physics
    radius = lambda x, y: np.hypot(x, y)
    flow.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: radius(x, y) < R1 + 1e-6), lambda x, y: (-W * y, W * x))
    flow.addBC_NoSlipEdges(mesh.boundary_edges(lambda x, y: radius(x, y) > R2 - 1e-2))
    side = lambda x, y: abs(np.arctan2(y, x) - A) < 1e-6 and R1 + 1e-6 < radius(x, y) < R2 - 1e-6
    model.addPeriodic(mesh.boundary_edges(side), angle=-A)
    _solve(model)
    xy = np.array(mesh.coords)[:, :2]
    r = np.hypot(*xy.T)
    u = np.array(flow.var['u'].values).reshape(-1, 2)
    u_t, u_r = (-xy[:, 1] * u[:, 0] + xy[:, 0] * u[:, 1]) / r, (xy[:, 0] * u[:, 0] + xy[:, 1] * u[:, 1]) / r
    B = W * R1 ** 2 / (R1 ** 2 - R2 ** 2)
    error = np.abs(u_t - (B * r - B * R2 ** 2 / r)).max() / (W * R1)
    print(f"    Taylor-Hood: u_theta {error:.1e}, u_r {np.abs(u_r).max() / (W * R1):.1e}")
    assert error < 5e-4 and np.abs(u_r).max() < 5e-4 * W * R1, error


# ----- developed channel of a single screw -----

D, H, PITCH, E, MU = 40e-3, 4e-3, 40e-3, 4e-3, 1000.0


def test_developed_channel_against_tadmor():

    """Flights touching the barrel: the throughput converges to Tadmor's formula with the shape factors F_d, F_p at second order, against the
    pressure too (the flow down the channel is exact for that problem). The power of the barrel is the dissipation plus the work against the
    pressure also with the corners where the flights touch the barrel (they belong to the flights)."""

    errors = []
    for nx, ny in ((12, 4), (24, 8)):
        channel = ScrewChannel(D, H, PITCH, E, mu=MU, nx=nx, ny=ny)
        for gradient in (0.0, 2e6):
            result = channel.solve(60.0, gradient)
            errors.append(result['Q'] / result['Q_tadmor'] - 1.0)
            assert abs(result['power'] / (result['dissipation'] + gradient * result['Q']) - 1.0) < 1e-7, result
    print("    Q / Q_Tadmor - 1:", ", ".join(f"{e:+.1e}" for e in errors))
    assert abs(errors[0]) < 8e-3 and abs(errors[2]) < 2e-3 and abs(errors[0] / errors[2]) > 3.5, errors
    assert abs(errors[1]) < 8e-3 and abs(errors[3]) < 2e-3, errors


def test_flight_clearance_leakage_and_energy():

    """With a flight clearance the cell is periodic across the channel: the leakage over the flight is the drag of the barrel, V_bx delta / 2,
    plus the pressure flow delta^3 dP / (12 mu e) of the rise dP over one turn (lubrication over the flight tip); the power of the barrel is
    the dissipation plus the work against the pressure (Newtonian and power law)."""

    delta = 0.2e-3
    channel = ScrewChannel(D, H, PITCH, E, clearance=delta, mu=MU, nx=12, ny=4, n_gap=3, n_flight=6)
    still, pumping = channel.solve(60.0, 0.0), channel.solve(60.0, 2e6)
    drag = channel.barrel_velocity(60.0)[0] * delta / 2.0
    rise = 2e6 * np.cos(channel.phi) * channel.period
    pressure_flow = -delta ** 3 * rise / (12.0 * MU * E)
    print(f"    leakage {still['leakage']:.3e} (drag {drag:.3e}); pressure part {pumping['leakage'] - still['leakage']:.3e} "
          f"(lubrication {pressure_flow:.3e}); Q {still['Q'] * 1e6:.3f} cm3/s against {still['Q_tadmor'] * 1e6:.3f} without clearance")
    assert abs(still['leakage'] / drag - 1.0) < 0.05, (still['leakage'], drag)
    assert abs((pumping['leakage'] - still['leakage']) / pressure_flow - 1.0) < 0.15
    assert still['Q'] < still['Q_tadmor']
    for result, gradient in ((still, 0.0), (pumping, 2e6)):
        assert abs(result['power'] / (result['dissipation'] + gradient * result["Q"]) - 1.0) < 1e-7
    law = ScrewChannel(D, H, PITCH, E, clearance=delta, law=PowerLaw(2e4, 0.4), nx=12, ny=4, n_gap=3, n_flight=6)
    result = law.solve(60.0, 2e6)
    print(f"    power law: power {result['power']:.1f} W/m, dissipation + gradient Q {result['dissipation'] + 2e6 * result['Q']:.1f}")
    assert abs(result['power'] / (result['dissipation'] + 2e6 * result["Q"]) - 1.0) < 1e-7


# ----- crest gap of a self-wiping screw -----

R, C, RB, OMEGA = 19e-3, 32e-3, 20e-3, 2.0 * np.pi


def _refined_disk(fine):

    def build():
        gmsh.model.occ.addDisk(0, 0, 0, RB, RB)
        gmsh.model.occ.synchronize()

    def fields():
        field = gmsh.model.mesh.field
        distance = field.add("Distance")
        field.setNumbers(distance, "CurvesList", [c[1] for c in gmsh.model.getEntities(1)])
        field.setNumber(distance, "Sampling", 400)
        threshold = field.add("Threshold")
        field.setNumber(threshold, "InField", distance)
        for name, value in (("SizeMin", fine), ("SizeMax", 1.5e-3), ("DistMin", 1.5e-3), ("DistMax", 4e-3)):
            field.setNumber(threshold, name, value)
        field.setAsBackgroundMesh(threshold)
        for option in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
            gmsh.option.setNumber(option, 0)

    return _gmsh(build, 2, fields=fields)


def _fitted_torque(fine):

    """The same rotor with a body-fitted mesh, in the frame of the screw (the barrel turns backwards): the torque from the dissipation."""

    def build():
        occ = gmsh.model.occ
        theta = np.linspace(0, 2 * np.pi, 721)[:-1]
        r = Shapes.booy_radius(theta, 2, C, R)
        points = [occ.addPoint(ri * np.cos(t), ri * np.sin(t), 0) for ri, t in zip(r, theta)]
        profile = occ.addPlaneSurface([occ.addCurveLoop([occ.addBSpline(points + [points[0]])])])
        occ.cut([(2, occ.addDisk(0, 0, 0, RB, RB))], [(2, profile)])
        occ.synchronize()

    mesh = _gmsh(build, 2, size=fine)
    model = Model(name='ajustada', dim=2, mesh=mesh, mat=material('X', miu=MU), psc=ff)
    model.physics.addBC_NoSlipEdges(mesh.boundary_edges(lambda x, y: np.hypot(x, y) < RB - 0.3e-3))
    model.physics.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: np.hypot(x, y) > RB - 0.3e-3), lambda x, y: (OMEGA * y, -OMEGA * x))
    _solve(model)
    disc = model.geometry
    U = np.array(model.physics.var['u'].values).reshape(-1, 2)
    G = np.einsum('egka,ekb->egba', disc.B, U[disc.conn])
    strain = 0.5 * (G + np.swapaxes(G, 2, 3))
    return float(np.sum(disc.detJw * 2 * MU * np.einsum('egab,egab->eg', strain, strain))) / OMEGA


def test_crest_gap_of_a_self_wiping_screw():

    """A two-flight Booy rotor turning in a round barrel (1 mm crest gap), immersed in a mesh of the barrel. In the frame of the screw the
    flow is steady: the same flow rate through every radial line, and across each crest the pressure jump that Reynolds gives for it.
    The torque against a body-fitted mesh of the same rotor; the stiff penalty deep inside the part (interior_penalty) keeps the melt from
    seeping through it."""

    mesh = _refined_disk(0.3e-3)
    torques = {}
    for interior in (100.0, 1e4):
        model = Model(name='rotor', dim=2, mesh=mesh, mat=material('X', miu=MU), psc=ff)
        model.physics.addBC_NoSlipEdges(mesh.boundary_edges())
        rotor = model.physics.addMovingBody(MovingBody(Shapes.booy_profile(2, C, R), RigidMotion((0, 0), omega=OMEGA),
                                                       interior_penalty=interior))
        _solve(model)
        torques[interior] = -body_loads(model, rotor)['torque']
    gaps = crest_gaps(model, rotor, 2, C, R, RB, MU)
    q = np.array([radial_flux(model, (0, 0), a, C - R - 2e-3, RB, OMEGA) for a in np.linspace(0.1, np.pi - 0.1, 12)])
    reference = _fitted_torque(0.3e-3)
    for g in gaps:
        print(f"    crest at {np.degrees(g['angle']):5.1f} deg: q {g['q']:.3e} m2/s, dp {g['dp'] / 1e5:.2f} bar, "
              f"lubrication {g['q_lubrication']:.3e} ({g['q_lubrication'] / g['q'] - 1:+.3f})")
    print(f"    flow rate around the rotor: spread {np.ptp(q) / abs(q.mean()):.3f}; torque {torques[100.0]:.2f} (C inside 100), "
          f"{torques[1e4]:.2f} (1e4), body-fitted {reference:.2f} N m/m")
    assert all(g['valid'] for g in gaps)
    assert all(abs(g['q_lubrication'] / g['q'] - 1.0) < 0.04 for g in gaps), gaps
    assert np.ptp(q) / abs(q.mean()) < 0.05, q
    assert abs(torques[1e4] / reference - 1.0) < 0.025 and abs(torques[1e4] / reference - 1.0) < abs(torques[100.0] / reference - 1.0)


def _twin_screw_power(fine, interior=None):

    """Power of a two-flight co-rotating pair (C = 32, R = 19 mm, 1 mm between the screws and at the crests) at angle 0, Taylor-Hood, 60 rpm:
    immersed screws in a mesh of the barrel with `fine` in the gaps (interior: their interior_penalty), or with interior=None a body-fitted
    mesh of the melt alone with the screws as moving walls (the power from the dissipation)."""

    CL, offset = 1e-3, Shapes.twin_screw_offset(2)
    centers = ((0.0, 0.0), (C, 0.0))
    profiles = [Shapes.booy_profile(2, C, R, center, clearance=CL) for center in centers]

    def build():
        occ = gmsh.model.occ
        barrel = occ.fuse([(2, occ.addDisk(0, 0, 0, RB, RB))], [(2, occ.addDisk(C, 0, 0, RB, RB))])[0]
        if interior is None:
            holes = []
            for (cx, cy), turn in zip(centers, (0.0, offset)):
                theta = np.linspace(0, 2 * np.pi, 1441)[:-1]
                r = Shapes.booy_radius(theta, 2, C - CL, R)
                points = [occ.addPoint(cx + ri * np.cos(t + turn), cy + ri * np.sin(t + turn), 0) for ri, t in zip(r, theta)]
                holes.append((2, occ.addPlaneSurface([occ.addCurveLoop([occ.addBSpline(points + [points[0]])])])))
            occ.cut(barrel, holes)
        occ.synchronize()

    def fields():
        field = gmsh.model.mesh.field
        distance = field.add("Distance")
        field.setNumbers(distance, "CurvesList", [c[1] for c in gmsh.model.getEntities(1)])
        field.setNumber(distance, "Sampling", 1500)
        threshold = field.add("Threshold")
        field.setNumber(threshold, "InField", distance)
        for name, value in (("SizeMin", fine), ("SizeMax", 1e-3), ("DistMin", 1.2e-3), ("DistMax", 4e-3)):
            field.setNumber(threshold, name, value)
        ball = field.add("Ball")
        for name, value in (("XCenter", C / 2), ("YCenter", 0.0), ("Radius", 7e-3), ("Thickness", 3e-3), ("VIn", fine), ("VOut", 1e-3)):
            field.setNumber(ball, name, value)
        both = field.add("Min")
        field.setNumbers(both, "FieldsList", [threshold, ball])
        field.setAsBackgroundMesh(both)
        for option in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
            gmsh.option.setNumber(option, 0)

    mesh = _gmsh(build, 2, fields=fields)
    model = Model(name='doble husillo', dim=2, mesh=mesh, mat=material('X', miu=MU), psc=ff)
    flow = model.physics
    if interior is not None:
        flow.addBC_NoSlipEdges(mesh.boundary_edges())
        bodies = [flow.addMovingBody(MovingBody(profile, RigidMotion(center, omega=OMEGA, angle0=turn), interior_penalty=interior))
                  for profile, center, turn in zip(profiles, centers, (0.0, offset))]
        _solve(model)
        return -OMEGA * sum(body_loads(model, b)['torque'] for b in bodies)
    turned = Shapes.booy_profile(2, C, R, (0.0, 0.0), clearance=CL)

    def right(x, y):
        c, s = np.cos(-offset), np.sin(-offset)
        return turned(np.array([c * (x - C) - s * y, s * (x - C) + c * y]))

    on_barrel = lambda x, y: min(np.hypot(x, y), np.hypot(x - C, y)) > RB - 0.2e-3
    left_wall = lambda x, y: not on_barrel(x, y) and abs(profiles[0](np.array([x, y]))) < abs(right(x, y))
    flow.addBC_NoSlipEdges(mesh.boundary_edges(on_barrel))
    flow.addBC_VelocityEdges(mesh.boundary_edges(left_wall), lambda x, y: (-OMEGA * y, OMEGA * x))
    flow.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: not on_barrel(x, y) and not left_wall(x, y)),
                             lambda x, y: (-OMEGA * y, OMEGA * (x - C)))
    _solve(model)
    disc = model.geometry
    U = np.array(flow.var['u'].values).reshape(-1, 2)
    G = np.einsum('egka,ekb->egba', disc.B, U[disc.conn])
    strain = 0.5 * (G + np.swapaxes(G, 2, 3))
    return float(np.sum(disc.detJw * 2 * MU * np.einsum('egab,egab->eg', strain, strain)))


def test_twin_screw_power_against_a_body_fitted_mesh():

    """Two-flight co-rotating screws at one angle: the pressure across the crests is about 100 bar, and with the penalty of the wall
    (C = 100) also in the coarse interior of the screws the melt seeps through them and the power is a third short (and stays so as the
    gaps are refined). With the stiff interior (interior_penalty = 1e4) it is within 11 % with 0.3 mm in the 1 mm gaps (first order: 9.2, 5.5,
    3.8 % with 0.3, 0.2, 0.14 mm). The body-fitted power does not change from 0.2 to 0.06 mm (17142, 17141, 17140 W/m)."""

    reference = _twin_screw_power(0.2e-3)
    soft, stiff = _twin_screw_power(0.3e-3, 100.0), _twin_screw_power(0.3e-3, 1e4)
    print(f"    body-fitted {reference:.0f} W/m; immersed {stiff:.0f} ({stiff / reference - 1:+.1%}), with C = 100 inside "
          f"{soft:.0f} ({soft / reference - 1:+.1%})")
    assert abs(reference / 17141.0 - 1.0) < 2e-3, reference
    assert abs(stiff / reference - 1.0) < 0.11 and soft / reference < 0.75, (stiff, soft, reference)


TESTS = [
    test_periodic_channel_with_a_pressure_jump,
    test_rotational_periodicity_of_a_couette_sector,
    test_developed_channel_against_tadmor,
    test_flight_clearance_leakage_and_energy,
    test_crest_gap_of_a_self_wiping_screw,
    test_twin_screw_power_against_a_body_fitted_mesh,
]


if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as exc:
            failed += 1
            traceback.print_exc()
            print(f"FAIL  {t.__name__} {exc!r}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
