"""Heat with parts that move through a fixed mesh (Source/Physics/MovingBody.py: SolidBody, ImmersedHeatTerm, PeriodAverage; ht.addSolidBody,
ht.setPeriodAverage): conduction through an immersed cylinder of another material, Couette flow with viscous heating against the exact
temperature and the power of the torque (part without and with a held temperature), a hot spot carried round by a turning part, the tangent of
the coupled problem, the means over a period (exact heat balance, the same answer as the coupled problem for a round part), the clearance of
the Booy profiles, and the refusals.

Run from the project root:  python Test/test_moving_heat.py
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
from Source.Physics.HeatTransfer import ht
from Source.Physics.MovingBody import (MovingBody, RigidMotion, PeriodAverage, body_loads, body_temperature, quasi_steady_sweep)
from Source.enums import ElementType, StudyType, ProblemType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)

R1, R2 = 0.5, 1.0


def disk(size, R=1.0, order=1):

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


def radius_of(mesh):
    return np.hypot(*np.array(mesh.coords[:, :2]).T)


def steady(model, nonlinear=False):
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear if nonlinear else None, Method=SolverType.direct,
                              Solver=DirectSolvers.PARDISO)
    model.solve()


# ----- conduction through the part -----

def composite(size, omega=0.0, ks=10.0):

    """Uniform source 1 in the disk of radius 1 (k = 1) at T = 0, with a part of radius 0.5 and conductivity ks: T = (1 - r^2) / 4 outside,
    (1 - R1^2) / 4 + (R1^2 - r^2) / (4 ks) inside."""

    mesh = disk(size)
    model = Model(name='cilindro', dim=2, mesh=mesh, mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=ht)
    heat = model.physics
    heat.setSource(1.0)
    heat.addBC_TemperatureEdges(mesh.boundary_edges(), 0.0)
    heat.addSolidBody(MovingBody(Shapes.circle(R1), RigidMotion((0.0, 0.0), omega=omega)), k=ks, rho_cp=5.0)
    steady(model)
    r = radius_of(mesh)
    exact = np.where(r < R1, (R2 ** 2 - R1 ** 2) / 4 + (R1 ** 2 - r ** 2) / (4 * ks), (R2 ** 2 - r ** 2) / 4)
    return np.abs(np.array(heat.var['T'].values) - exact).max() / exact.max()


def test_conduction_through_an_immersed_cylinder():

    """A cylinder ten times more conductive than its surroundings, on a mesh that does not see it: first order in h, and turning it changes
    nothing (its rotation carries its heat along circles of the same temperature)."""

    e1, e2 = composite(0.05), composite(0.025)
    turning = composite(0.05, omega=3.0)
    print(f"    composite cylinder: {e1:.2%} -> {e2:.2%}; turning {turning:.2%}")
    assert e1 < 0.03 and e2 < 0.012 and e2 < 0.6 * e1, (e1, e2)
    assert abs(turning - e1) < 1e-3, (turning, e1)


# ----- Couette with viscous heating -----

def couette_heat(size, held=None, ks=40.0):

    """A cylinder of radius 0.5 turning at omega = 1 in a fixed wall of radius 1 at T = 0, mu = k = 1, viscous heating. B = omega R1^2 R2^2 /
    (R2^2 - R1^2); the dissipation 4 mu B^2 / r^4 heats the gap. Adiabatic part: k r T' = 2 B^2 (1 / r^2 - 1 / R1^2); held at T = 0: the same
    with the constant fixed by T(R1) = 0. Returns the model, the solid, the body and the exact T, power and heat into the part."""

    mesh = disk(size)
    model = Model(name='couette', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=1.0, k=1.0, Cp=1.0), psc=[ff, ht])
    flow, heat = model.physics.fluid, model.physics.heat
    flow.setViscousHeating(True)
    model.physics.setVelocity('u')
    flow.addBC_NoSlipEdges(mesh.boundary_edges())
    heat.addBC_TemperatureEdges(mesh.boundary_edges(), 0.0)
    body = flow.addMovingBody(MovingBody(Shapes.circle(R1), RigidMotion((0.0, 0.0), omega=1.0)))
    solid = heat.addSolidBody(body, k=ks, rho_cp=3.0, temperature=held)
    steady(model, nonlinear=True)
    B2 = (R1 ** 2 * R2 ** 2 / (R2 ** 2 - R1 ** 2)) ** 2
    power = 4 * np.pi * B2 * (1 / R1 ** 2 - 1 / R2 ** 2)
    f = lambda r: -B2 / r ** 2                                    # integral of 2 B^2 / r^3
    r = np.maximum(radius_of(mesh), R1)
    if held is None:
        exact, into_part = f(r) - f(R2) + 2 * B2 / R1 ** 2 * np.log(R2 / r), 0.0
    else:
        c1 = -(f(R2) - f(R1)) / np.log(R2 / R1)
        exact = f(r) - f(R1) + c1 * np.log(r / R1)
        into_part = 2 * np.pi * (2 * B2 / R1 ** 2 + c1)            # -2 pi R1 k T'(R1): what the held part takes out
    return model, solid, body, exact, power, into_part


def test_couette_with_viscous_heating():

    """Adiabatic part: the temperature of the gap and of the part (uniform) converge at first order, and the heat through the wall equals the
    power of the torque to 1e-3 (the dissipation of the penalty is a source too). Part held at T = 0: the split of the heat between the part and
    the wall converges at first order, and both add up to the power."""

    for size, tol_T in ((0.05, 0.025), (0.025, 0.012)):
        model, solid, body, exact, power, _ = couette_heat(size)
        heat = model.physics.heat
        T = np.array(heat.var['T'].values)
        error = np.abs(T - exact).max() / exact.max()
        torque_power = -body_loads(model, body)['torque']
        wall = -heat.boundaryFlux(model.mesh.boundary_edges())
        inside = body_temperature(model, solid)
        print(f"    adiabatic, h = {size}: T {error:.2%}; heat out {wall:.4f}, torque power {torque_power:.4f} (exact {power:.4f}); "
              f"part {inside['min']:.4f}..{inside['max']:.4f} (exact {exact.max():.4f})")
        assert error < tol_T, (size, error)
        assert abs(wall / torque_power - 1.0) < 1e-3, (wall, torque_power)
        assert abs(torque_power / power - 1.0) < 0.03
        assert inside['max'] - inside['min'] < 2e-3 * exact.max() and abs(inside['mean'] / exact.max() - 1.0) < tol_T
        assert inside['heat'] == 0.0

    errors = []
    for size in (0.05, 0.025):
        model, solid, body, exact, power, into_part = couette_heat(size, held=0.0)
        heat = model.physics.heat
        taken = body_temperature(model, solid)['heat']
        wall = -heat.boundaryFlux(model.mesh.boundary_edges())
        torque_power = -body_loads(model, body)['torque']
        errors.append(taken / into_part - 1.0)
        print(f"    held part, h = {size}: part takes {taken:.4f} (exact {into_part:.4f}), wall {wall:.4f}; sum {taken + wall:.4f} = "
              f"torque power {torque_power:.4f}")
        assert abs((taken + wall) / torque_power - 1.0) < 1e-3
    assert abs(errors[0]) < 0.08 and abs(errors[1]) < 0.04 and abs(errors[1]) < 0.6 * abs(errors[0]), errors


# ----- a part that carries its heat -----

def hot_spot(scheme, theta=1.0):

    mesh = disk(0.03)
    model = Model(name='mancha', dim=2, mesh=mesh, mat=material('X', k=1e-5, rho=1.0, Cp=1.0), psc=ht)
    heat = model.physics
    heat.addBC_TemperatureEdges(mesh.boundary_edges(), 0.0)
    heat.addSolidBody(MovingBody(Shapes.circle(0.9), RigidMotion((0.0, 0.0), omega=2.0 * np.pi)), k=1e-5, rho_cp=1.0)
    spot = lambda x, y: np.exp(-((x - 0.5) ** 2 + y ** 2) / 0.1 ** 2)
    heat.initField('T', spot)
    model.solverConfiguration(Study=StudyType.transient, Method=SolverType.direct, Solver=DirectSolvers.PARDISO, timeStep=0.01,
                              totalTime=0.25, timeScheme=scheme, timeDisc=theta)
    model.solve()
    xy = np.array(mesh.coords[:, :2])
    T = np.array(heat.var['T'].values)
    return xy[np.argmax(T)], T.max()


def test_a_turning_part_carries_its_heat():

    """Heat alone: a part of radius 0.9 turning once per second with a hot spot at (0.5, 0) and nearly no conduction. After a quarter turn the
    spot is at (0, 0.5), with BDF2 and with Crank-Nicolson (the capacity of the part is a full mass in both)."""

    for scheme, theta in (('BDF2', 1.0), ('theta', 0.5)):
        where, peak = hot_spot(scheme, theta)
        print(f"    {scheme}: spot at ({where[0]:+.3f}, {where[1]:.3f}), peak {peak:.2f}")
        assert np.hypot(where[0], where[1] - 0.5) < 0.07, where
        assert 0.6 < peak < 1.01, peak


def test_coupled_tangent_with_moving_solids():

    """Velocity, pressure and temperature with a translating and turning box (flow and heat) and a turning held disk (heat only), viscous
    heating with the dissipation of the penalty: the tangent against finite differences, steady and inside a Crank-Nicolson step."""

    mesh = disk(0.35)
    model = Model(name='tangente', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=1.0, k=1.0, Cp=2.0), psc=[ff, ht])
    flow, heat = model.physics.fluid, model.physics.heat
    flow.setViscousHeating(True)
    model.physics.setVelocity('u')
    flow.addBC_NoSlipEdges(mesh.boundary_edges())
    box = flow.addMovingBody(MovingBody(Shapes.box((0.0, 0.0), (1.0, 0.3)), RigidMotion((0.0, 0.0), omega=1.3, velocity=(0.1, 0.0))))
    heat.addSolidBody(box, k=7.0, rho_cp=5.0)
    heat.addSolidBody(MovingBody(Shapes.circle(0.2, (0.4, 0.4)), RigidMotion((0.4, 0.4), omega=-2.0)), k=3.0, rho_cp=0.5, temperature=1.5)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    layout, system = model.layout, model._system()
    rng = np.random.default_rng(1)
    x = rng.normal(size=layout.ndof)
    try:
        for context in (None, {'alpha': 3.0, 'beta': rng.normal(size=layout.ndof), 'theta': 0.5, 'x_old': x, 'dt': 0.3}):
            system.time = context
            system.set_time(0.37)
            J = system._assemble(x)[0].toarray()
            FD = np.zeros_like(J)
            for k in range(layout.ndof):
                e = np.zeros(layout.ndof)
                e[k] = 1e-6
                FD[:, k] = (system._assemble(x + e)[1] - system._assemble(x - e)[1]) / 2e-6
            error = np.abs(J - FD).max() / np.abs(FD).max()
            assert error < 1e-7, (context is not None, error)
    finally:
        system.time = None


# ----- means over a period -----

def flow_sweep(mesh, bodies, period, n=6, mu=1.0):
    model = Model(name='barrido', dim=2, mesh=mesh, mat=material('X', miu=mu), psc=ff)
    model.physics.addBC_NoSlipEdges(mesh.boundary_edges())
    for body in bodies:
        model.physics.addMovingBody(body)
    model.solverConfiguration(Study=StudyType.steady_state, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    sweep = quasi_steady_sweep(model, np.linspace(0.0, period, n + 1)[:-1])
    return model, sweep


def averaged_heat(mesh, average, solids, k=1.0, rho_cp=1.0, supg=False):
    model = Model(name='calor medio', dim=2, mesh=mesh, mat=material('X', k=k, rho=rho_cp, Cp=1.0), psc=ht)
    heat = model.physics
    heat.setPeriodAverage(average)
    if supg:
        heat.setStabilization('SUPG')
    heat.addBC_TemperatureEdges(mesh.boundary_edges(), 0.0)
    out = [heat.addSolidBody(body, **props) for body, props in solids]
    steady(model)
    return model, out


def test_period_average_of_a_round_part_is_the_coupled_answer():

    """A turning cylinder is the same at every angle: the means of a sweep give the temperature of the coupled steady problem (to the
    correction of the flux, which is of the size of the discretization error), and the heat out equals the heat generated exactly. With linear
    elements the power of the torque is larger by the work of the pressure on the compression that PSPG allows (here 2e-4)."""

    model, solid, body, exact, power, _ = couette_heat(0.05)
    coupled = np.array(model.physics.heat.var['T'].values)
    mesh = model.mesh
    body = MovingBody(Shapes.circle(R1), RigidMotion((0.0, 0.0), omega=1.0))
    flow_model, sweep = flow_sweep(mesh, [body], 2 * np.pi, n=3)
    average = PeriodAverage(flow_model, sweep, 2 * np.pi)
    heat_model, (avg_solid,) = averaged_heat(mesh, average, [(body, {'k': 40.0, 'rho_cp': 3.0})], rho_cp=1.0)
    T = np.array(heat_model.physics.var['T'].values)
    wall = -heat_model.physics.boundaryFlux(mesh.boundary_edges())
    difference = np.abs(T - coupled).max() / coupled.max()
    generated = float(np.sum(flow_model.geometry.detJw * average.dissipation))
    print(f"    round part: averaged against coupled {difference:.1e}; heat out {wall:.6f} = dissipation {generated:.6f}, mean power "
          f"{average.power:.6f} (linear elements: PSPG)")
    assert difference < 2e-3, difference
    assert abs(wall / generated - 1.0) < 1e-9
    assert abs(wall / average.power - 1.0) < 1e-3
    assert abs(body_temperature(heat_model, avg_solid)['mean'] / exact.max() - 1.0) < 0.03


def test_period_average_of_an_impeller_balances_the_heat():

    """A two-blade impeller (Taylor-Hood: the power of the torque is the dissipation exactly): the means of a sweep over half a turn, with a
    Peclet number of 100 and SUPG. The heat out through the wall (and the held hub) equals the mean power to 1e-9, also with the part of the
    convection that a mean velocity free of divergence only against linear pressures would turn into false heat. The fraction of time inside
    the blades depends only on the radius."""

    mesh = disk(0.1, order=2)
    blades = MovingBody(Shapes.impeller(2, 0.6, 0.12, 0.15), RigidMotion((0.0, 0.0), omega=1.0))
    flow_model, sweep = flow_sweep(mesh, [blades], np.pi, n=6, mu=1.0)
    average = PeriodAverage(flow_model, sweep, np.pi)
    hub = Shapes.circle(0.1)
    for props in ({'k': 40.0, 'rho_cp': 4.0}, {'k': 40.0, 'rho_cp': 4.0, 'temperature': 0.0, 'core': hub}):
        model, (solid,) = averaged_heat(mesh, average, [(blades, props)], k=0.01, rho_cp=1.0, supg=True)
        wall = -model.physics.boundaryFlux(mesh.boundary_edges())
        taken = body_temperature(model, solid)['heat']
        print(f"    impeller{' with a held hub' if 'core' in props else ''}: wall {wall:.6f} + part {taken:.6f} = mean power "
              f"{average.power:.6f} (from {average.power_per_time.min():.4f} to {average.power_per_time.max():.4f})")
        assert abs((wall + taken) / average.power - 1.0) < 1e-9
        if 'core' in props:
            assert taken > 0.1 * average.power
    X = average.fraction(blades)
    r = np.hypot(*np.moveaxis(average.x, -1, 0))
    ring = (r > 0.3) & (r < 0.32)
    assert X[ring].std() < 0.02 and 0.03 < X[ring].mean() < 0.2, (X[ring].mean(), X[ring].std())


def test_booy_profiles_with_a_clearance():

    """The clearance leaves that gap between the screws at every angle (and the tip radius as it was); without it they touch."""

    C, R, n = 32.0, 19.0, 2
    theta = np.linspace(0.0, 2 * np.pi, 4000, endpoint=False)
    for clearance in (0.0, 1.0):
        gaps = []
        for angle in np.linspace(0.0, np.pi / 2, 7):
            r = Shapes.booy_radius(theta, n, C - clearance, R)
            a = np.c_[r * np.cos(theta + angle), r * np.sin(theta + angle)]
            b = np.c_[r * np.cos(theta + angle + Shapes.twin_screw_offset(n)) + C, r * np.sin(theta + angle + Shapes.twin_screw_offset(n))]
            near_a = a[a[:, 0] > C / 2 - 8.0]
            near_b = b[b[:, 0] < C / 2 + 8.0]
            gaps.append(np.min(np.linalg.norm(near_a[:, None] - near_b[None], axis=-1)))
        print(f"    clearance {clearance}: gap between the screws {min(gaps):.3f} to {max(gaps):.3f}")
        assert abs(min(gaps) - clearance) < 0.03 and max(gaps) < clearance + 0.05, gaps
    tip = Shapes.booy_profile(n, C, R, clearance=1.0)
    assert tip.inside(np.array([[R - 0.01, 0.0]]))[0] and not tip.inside(np.array([[R + 0.01, 0.0]]))[0]


def test_refusals():

    body = MovingBody(Shapes.circle(0.3), RigidMotion((0.0, 0.0), omega=1.0))
    for kwargs in ({'k': 0.0, 'rho_cp': 1.0}, {'k': 1.0, 'rho_cp': 1.0, 'core': Shapes.circle(0.1)}):
        try:
            Model(name='x', dim=2, mesh=disk(0.3), mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=ht).physics.addSolidBody(body, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {kwargs}")

    model = Model(name='x', dim=2, mesh=disk(0.3), mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=ht)
    model.physics.setConductivityLaw(lambda T: 1.0 + 0.0 * T)
    model.physics.addSolidBody(body, k=1.0, rho_cp=1.0)
    try:
        steady(model, nonlinear=True)
    except NotImplementedError:
        pass
    else:
        raise AssertionError("a conductivity law accepted with a part")

    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (4, 4), ElementType.quadrilateral)
    model = Model(name='axi', dim=2, mesh=mesh, mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=ht, axisymmetric=True)
    model.physics.addSolidBody(MovingBody(Shapes.circle(0.2, (0.0, 0.5)), RigidMotion((0.0, 0.5), omega=1.0)), k=1.0, rho_cp=1.0)
    try:
        steady(model)
    except ValueError:
        pass
    else:
        raise AssertionError("a turning part accepted in axisymmetry")

    mesh = disk(0.3)
    flow_model, sweep = flow_sweep(mesh, [body], np.pi, n=2)
    for times, period in ((np.array([0.0, 1.0, 1.5]), 2.0), (sweep['times'], 2 * np.pi)):
        try:
            PeriodAverage(flow_model, dict(sweep, times=times), period)
        except ValueError:
            pass
        else:
            raise AssertionError("a sweep that is not one period at uniform times accepted")
    average = PeriodAverage(flow_model, sweep, np.pi)
    try:
        averaged_heat(disk(0.25), average, [])
    except ValueError:
        pass
    else:
        raise AssertionError("the means of another mesh accepted")
    try:
        Shapes.booy_profile(2, 32.0, 19.0, clearance=13.0)
    except ValueError:
        pass
    else:
        raise AssertionError("a clearance deeper than the channel accepted")


if __name__ == "__main__":
    tests = [test_conduction_through_an_immersed_cylinder, test_couette_with_viscous_heating, test_a_turning_part_carries_its_heat,
             test_coupled_tangent_with_moving_solids, test_period_average_of_a_round_part_is_the_coupled_answer,
             test_period_average_of_an_impeller_balances_the_heat, test_booy_profiles_with_a_clearance, test_refusals]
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
