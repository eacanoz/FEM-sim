"""Stage M4 of the multiphase plan (docs/PLAN_MULTIFASE.md): filling of a slit with a melt that pushes air out (the air is a fluid of tiny viscosity
that leaves through the outlet at p = 0), Stokes + conservative level set. Pressure rise against the lubrication solution, mass, the steady front
of the fountain flow (kinematic condition), symmetry and the effect of the viscosity of the air.

Run from the project root:  python Test/test_mold_filling.py
"""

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
from Source.Physics.LevelSet import LevelSet
from Source.Physics.MoldFilling import Phase, MeltAirViscosity, MoldFilling
from Source.Physics.Rheology import PowerLaw
from Source.enums import ElementType, StudyType, ProblemType, SolverType, DirectSolvers

L, H, U = 2.0, 0.5, 1.0


def slit(ny, ratio, melt=2.0, reference=None):

    """Slit L x H, parabolic inlet of mean speed U, no-slip walls, outlet at p = 0 (the vent), the melt already in the first three elements."""

    nx = 4 * ny
    mesh = Mesh()
    mesh.generate2DMesh((L, H), (nx, ny), ElementType.quadrilateral)
    model = Model(name='slit', dim=2, mesh=mesh, mat=material('X', miu=2.0), psc=[ff, Phase])
    flow = model.physics.fluid
    inlet = mesh.boundary_edges(lambda x, y: x < 1e-9)
    walls = mesh.boundary_edges(lambda x, y: y < 1e-9 or y > H - 1e-9)
    flow.addBC_VelocityEdges(inlet, lambda x, y: (6 * U * y * (H - y) / H ** 2, 0.0))
    flow.addBC_OutletEdges(mesh.boundary_edges(lambda x, y: x > L - 1e-9), 0.0, fully_developed=False)
    flow.addBC_NoSlipEdges(walls)
    flow.setViscosityLaw(MeltAirViscosity(melt, ratio, reference=reference), temperature='phi')
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    ls = LevelSet(mesh)
    ls.set_signed_distance(lambda x, y: 3 * L / nx - x)
    return MoldFilling(model, ls, inlet, wall_edges=walls), mesh


def front_mean(filling):

    """Mean over the rows of nodes off the walls of the x where phi crosses 1/2."""

    ls = filling.ls
    xy = ls.disc.node_xy
    xs = []
    for y in np.unique(xy[:, 1])[1:-1]:
        row = np.abs(xy[:, 1] - y) < 1e-9
        order = np.argsort(xy[row, 0])
        x, ph = xy[row, 0][order], ls.phi[row][order]
        k = np.flatnonzero(ph < 0.5)
        if len(k):
            xs.append(x[k[0] - 1] + (ph[k[0] - 1] - 0.5) / (ph[k[0] - 1] - ph[k[0]]) * (x[k[0]] - x[k[0] - 1]))
    return float(np.mean(xs)) if xs else 0.0


def fill(filling, until_x=1.6):

    """Runs until the front is at until_x; returns the arrays (front position, p at the gate, t)."""

    fronts = []

    def record(f):
        fronts.append(front_mean(f))
        return False

    filling.run(until=lambda f: front_mean(f) > until_x, max_steps=3000, on_step=record)
    n = len(fronts)
    h = filling.history[:n]
    return np.array(fronts), np.array([e['p_gate'] for e in h]), np.array([e['t'] for e in h])


def pressure_slope(front, p, lo=0.5, hi=1.5):
    sel = (front > lo) & (front < hi)
    return np.polyfit(front[sel], p[sel], 1)[0]


def test_air_viscosity_law():

    law = MeltAirViscosity(2.0, ratio=1e-3)
    mu = lambda phi: float(law(0.0, phi))
    print(f"   mu(phi = 1, 0.5, 0) = {mu(1.0):.4g}, {mu(0.5):.4g}, {mu(0.0):.4g}")
    assert abs(mu(1.0) - 2.0) < 1e-12 and abs(mu(0.0) - 2e-3) < 1e-15
    assert abs(mu(0.9) - 2.0) < 1e-12 and abs(mu(0.1) - 2e-3) < 1e-15                  # the tails do not soften the melt
    assert 2e-3 < mu(0.5) < 2.0
    shear = MeltAirViscosity(PowerLaw(2.0, 0.5), ratio=1e-3, reference=2.0)
    assert abs(float(shear(4.0, 1.0)) - float(PowerLaw(2.0, 0.5)(4.0, 0.0))) < 1e-12


def test_slit_filling_pressure_rise_and_mass():

    """The melt that comes in at a flow rate U H pushes the air out: while the front crosses the slit the pressure at the gate rises with the length of the
    full slit at the rate of the Poiseuille flow, 12 mu U / H^2 (the slit is long enough for the fountain flow at the front to be a constant offset). The
    integral of phi grows with what enters, and the front is a steady one: in the frame that moves at U the interface does not move, (u - U e_x) . n = 0."""

    mu = 2.0
    filling, mesh = slit(10, 1e-3)
    front, p, t = fill(filling)
    slope = pressure_slope(front, p)
    exact = 12 * mu * U / H ** 2
    v = np.array([e['volume'] for e in filling.history[:len(front)]])
    q = np.array([e['flow_in'] for e in filling.history[:len(front)]])
    dt = np.diff(np.r_[0.0, t])
    mass = np.abs(v - (v[0] - q[0] * dt[0]) - np.cumsum(q * dt)).max() / (L * H)
    speed = (front[-1] - front[len(front) // 4]) / (t[-1] - t[len(front) // 4])
    ls = filling.ls
    u = filling.model.sol['u']
    d = ls.delta()
    xy = ls.disc.node_xy
    near = (d > 0.3 * d.max()) & (xy[:, 1] > 0.03) & (xy[:, 1] < H - 0.03)
    kinematic = np.abs(np.einsum('na,na->n', (u - np.array([U, 0.0]))[near], ls.normal()[near]))
    print(f"   slope of p against the front {slope / exact - 1:+.2%} (lubrication {exact:.0f}), mass {mass:.1e}, front speed {speed:.3f} U, "
          f"kinematic condition: mean {kinematic.mean() / U:.3f}, steps {len(front)}")
    assert abs(slope / exact - 1) < 0.05
    assert mass < 5e-3
    assert 0.95 < speed / U < 1.15                      # the melt of the nodes of the wall is not in the integral of phi: h / H, first order
    assert kinematic.mean() < 0.12 * U


def test_the_front_is_symmetric_and_leads_at_the_center():

    """The geometry is symmetric about the middle of the slit: the front must be, to rounding, and its tip (the centre) leads the sides: a fountain flow."""

    filling, mesh = slit(8, 1e-3)
    fill(filling, until_x=1.2)
    ls = filling.ls
    xy = ls.disc.node_xy
    err = 0.0
    for y in np.unique(xy[:, 1]):
        a = np.flatnonzero(np.abs(xy[:, 1] - y) < 1e-9)
        b = np.flatnonzero(np.abs(xy[:, 1] - (H - y)) < 1e-9)
        err = max(err, np.abs(ls.phi[a][np.argsort(xy[a, 0])] - ls.phi[b][np.argsort(xy[b, 0])]).max())
    center = np.abs(xy[:, 1] - H / 2) < 1e-9
    x, ph = xy[center, 0], ls.phi[center]
    tip = x[np.argsort(x)][np.flatnonzero(ph[np.argsort(x)] < 0.5)[0]]
    print(f"   asymmetry {err:.1e}, tip of the front at {tip:.3f}, mean over the rows {front_mean(filling):.3f}")
    assert err < 1e-4
    assert tip > front_mean(filling) + 0.1 * H


def test_the_viscosity_of_the_air_matters_and_decreases_with_the_ratio():

    """The pressure rate with an air of 1e-2 of the viscosity of the melt is further from the lubrication solution than with 1e-3: the air resists."""

    exact = 12 * 2.0 * U / H ** 2
    errors = {}
    for ratio in (1e-2, 1e-3):
        filling, mesh = slit(10, ratio)
        front, p, _ = fill(filling)
        errors[ratio] = pressure_slope(front, p) / exact - 1
        print(f"   ratio {ratio:g}: slope {errors[ratio]:+.2%}")
    assert abs(errors[1e-3]) < abs(errors[1e-2]) and abs(errors[1e-3]) < 0.05


def test_power_law_melt_in_the_slit():

    """A power-law melt (n = 0.5): in the full part of the slit dp/dx = 2 tau_w / H with the wall shear rate (2n + 1)/n 2U/H of the slit."""

    K, n = 2.0, 0.5
    filling, mesh = slit(10, 1e-3, melt=PowerLaw(K, n), reference=K)
    front, p, _ = fill(filling)
    gamma_w = (2 * n + 1) / n * 2 * U / H
    exact = 2 * K * gamma_w ** n / H
    slope = pressure_slope(front, p)
    print(f"   slope {slope / exact - 1:+.2%} (exact {exact:.1f})")
    assert abs(slope / exact - 1) < 0.05


def test_axisymmetric_tube():

    """Tube of radius R = 0.25 filled along its axis (axisymmetric, x = r, y = z, 8 elements across the radius): the pressure gradient on the axis in the full
    part is 8 mu U / R^2 of Hagen-Poiseuille for the parabolic inlet of mean speed U, the volume (per radian) follows what enters and the flow rate is the
    one of the profile."""

    from Source.Pre_processing.Mesh import Mesh as _Mesh
    R, Lz, mu = 0.25, 2.0, 2.0
    nr, nz = 8, 64
    mesh = _Mesh()
    mesh.generate2DMesh((R, Lz), (nr, nz), ElementType.quadrilateral)
    model = Model(name='tube', dim=2, mesh=mesh, mat=material('X', miu=mu), psc=[ff, Phase], axisymmetric=True)
    flow = model.physics.fluid
    inlet = mesh.boundary_edges(lambda r, z: z < 1e-9)
    walls = mesh.boundary_edges(lambda r, z: r > R - 1e-9)
    flow.addBC_VelocityEdges(inlet, lambda r, z: (0.0, 2 * U * (1 - (r / R) ** 2)))
    flow.addBC_OutletEdges(mesh.boundary_edges(lambda r, z: z > Lz - 1e-9), 0.0, fully_developed=False)
    flow.addBC_NoSlipEdges(walls)
    flow.addBC_SymmetryEdges(mesh.boundary_edges(lambda r, z: r < 1e-9))
    flow.setViscosityLaw(MeltAirViscosity(mu, 1e-3), temperature='phi')
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    ls = LevelSet(mesh, axisymmetric=True)
    ls.set_signed_distance(lambda r, z: 3 * Lz / nz - z)
    filling = MoldFilling(model, ls, inlet, wall_edges=walls)
    v0 = ls.volume()
    xy = ls.disc.node_xy
    inside = (xy[:, 0] > 1e-9) & (xy[:, 0] < R - 1e-9)
    levels = np.unique(np.round(xy[inside, 1], 12))

    def front():
        mean = np.array([ls.phi[inside & (np.abs(xy[:, 1] - z) < 1e-12)].mean() for z in levels])
        k = np.flatnonzero(mean < 0.5)
        return levels[k[0] - 1] + (mean[k[0] - 1] - 0.5) / (mean[k[0] - 1] - mean[k[0]]) * (levels[k[0]] - levels[k[0] - 1]) if len(k) else 0.0

    while front() < 1.4:
        filling.step()
    u, p = filling.solve_flow()
    axis = np.abs(xy[:, 0]) < 1e-9
    order = np.argsort(xy[axis, 1])
    g = (np.interp(1.0, xy[axis, 1][order], p[axis][order]) - np.interp(0.4, xy[axis, 1][order], p[axis][order])) / 0.6
    exact = 8 * mu * U / R ** 2
    h = filling.history
    t = np.array([e['t'] for e in h])
    q = np.array([e['flow_in'] for e in h])
    mass = abs(h[-1]['volume'] - v0 - np.sum(q * np.diff(np.r_[0.0, t])))
    print(f"   dp/dz {-g / exact - 1:+.2%} of Hagen-Poiseuille, flow rate per radian {q[-1] / (R ** 2 * U / 2) - 1:+.2%} of R^2 U / 2, mass {mass / v0:.1e}")
    assert abs(-g / exact - 1) < 0.03
    assert abs(q[-1] / (R ** 2 * U / 2) - 1) < 0.01
    assert mass < 1e-3 * v0


if __name__ == "__main__":
    tests = [test_air_viscosity_law, test_slit_filling_pressure_rise_and_mass, test_the_front_is_symmetric_and_leads_at_the_center,
             test_the_viscosity_of_the_air_matters_and_decreases_with_the_ratio, test_power_law_melt_in_the_slit, test_axisymmetric_tube]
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
