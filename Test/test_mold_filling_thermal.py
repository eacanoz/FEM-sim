"""Stage M5 of the multiphase plan (docs/PLAN_MULTIFASE.md): filling with temperature. A Cross-WLF melt (mu depends on T and on the shear rate) enters a
slit at T_melt with the walls at T_mold; the air is the fluid of tiny viscosity of MoldFilling. Flow, pressure and temperature are solved together
at each step (implicit Euler, quasi-static flow) with the front held, then the front moves. Checked: the isothermal limit against the exact Cross
slit, an adiabatic melt that keeps its temperature at the front, the energy of the viscous heating, and the pressure gradient of the cooling melt
against HeleShawFilling (the thermal lubrication model of the repository).

Run from the project root:  python Test/test_mold_filling_thermal.py
"""

import os
import sys
import traceback

import matplotlib
matplotlib.use("Agg")

import numpy as np
import jax.numpy as jnp
from scipy.integrate import quad
from scipy.optimize import brentq

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.HeatTransfer import ht
from Source.Physics.HeleShaw import HeleShawFilling
from Source.Physics.LevelSet import LevelSet
from Source.Physics.MoldFilling import Phase, MeltAirViscosity, MoldFilling
from Source.Physics.Rheology import CrossWLF
from Source.enums import ElementType, StudyType, SolverType, DirectSolvers

LAW = CrossWLF(n=0.2619, tau_star=1.778e4, D1=4.378e17, D2=266.7, A1=39.22, A2=51.6, gamma_min=1e-2)
H, U = 2e-3, 0.025                                   # gap 2 mm, mean speed 25 mm/s
RHO, CP, K, K_AIR = 1000.0, 1800.0, 0.18, 0.025
MU0_230 = 4565.0                                     # LAW at 230 C, zero shear rate


def slit(L, ny, T_melt=230.0, T_mold=50.0, heating=True, adiabatic=False, ratio=1e-3):

    """Slit L x H (10 elements per ny along the length), parabolic inlet of mean speed U at T_melt, walls at T_mold (or adiabatic), vent at p = 0."""

    nx = 10 * ny
    mesh = Mesh()
    mesh.generate2DMesh((L, H), (nx, ny), ElementType.quadrilateral)
    model = Model(name='thermal_slit', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=RHO, Cp=CP, k=K), psc=[ff, ht, Phase])
    flow, heat = model.physics.fluid, model.physics.heat
    inlet = mesh.boundary_edges(lambda x, y: x < 1e-12)
    walls = mesh.boundary_edges(lambda x, y: y < 1e-12 or y > H - 1e-12)
    flow.addBC_VelocityEdges(inlet, lambda x, y: (6 * U * y * (H - y) / H ** 2, 0.0))
    flow.addBC_OutletEdges(mesh.boundary_edges(lambda x, y: x > L - 1e-12), 0.0, fully_developed=False)
    flow.addBC_NoSlipEdges(walls)
    flow.setViscosityLaw(MeltAirViscosity(LAW, ratio, reference=MU0_230), fields=('T', 'phi'))
    flow.setViscousHeating(heating)
    model.physics.setVelocity('u')
    model.physics.setStabilization('SUPG')
    heat.setConductivityLaw(lambda T, phi: K_AIR + (K - K_AIR) * jnp.clip((phi - 0.5) * 3.0 + 0.5, 0.0, 1.0), depends_on=('T', 'phi'))
    heat.addBC_TemperatureEdges(inlet, T_melt)
    if not adiabatic:
        heat.addBC_TemperatureEdges(walls, T_mold)
    model.physics.initField('T', T_melt)
    model.solverConfiguration(Study=StudyType.transient, Type=None, Method=SolverType.direct, Solver=DirectSolvers.PARDISO,
                              timeDisc=1.0, timeStep=1e-3, totalTime=1e-3)
    ls = LevelSet(mesh)
    ls.set_signed_distance(lambda x, y: 3 * L / nx - x)
    return MoldFilling(model, ls, inlet, wall_edges=walls, speed=1.5 * U), mesh


def temperature(filling):
    return np.array(filling.model.layout.split(np.array(filling.model._state()))['T'])


def pressure(filling):
    return np.array(filling.model.layout.split(np.array(filling.model._state()))['p'])


def front_mean(filling):
    ls = filling.ls
    xy = ls.disc.node_xy
    xs = []
    for y in np.unique(xy[:, 1])[1:-1]:
        row = np.abs(xy[:, 1] - y) < 1e-12
        order = np.argsort(xy[row, 0])
        x, ph = xy[row, 0][order], ls.phi[row][order]
        k = np.flatnonzero(ph < 0.5)
        if len(k):
            xs.append(x[k[0] - 1] + (ph[k[0] - 1] - 0.5) / (ph[k[0] - 1] - ph[k[0]]) * (x[k[0]] - x[k[0] - 1]))
    return float(np.mean(xs)) if xs else 0.0


def run_to(filling, x_end):
    while front_mean(filling) < x_end:
        filling.step()


def midline_gradient(filling, a, b):

    """dp/dx between x = a and x = b of the pressure averaged over the gap, at the present state."""

    xy = filling.ls.disc.node_xy
    p = pressure(filling)
    xs = np.unique(np.round(xy[:, 0], 12))
    mean = np.array([p[np.abs(xy[:, 0] - x) < 1e-12].mean() for x in xs])
    return (np.interp(b, xs, mean) - np.interp(a, xs, mean)) / (b - a)


def exact_cross_gradient(T=230.0):

    """dp/dx of the developed slit of mean speed U for the Cross-WLF melt at T, by integrating the shear rate across the gap (independent of the code)."""

    mu = lambda g: float(LAW(g * g, T))
    gamma = lambda tau: 0.0 if tau < 1e-6 else brentq(lambda g: g * mu(g) - tau, 1e-12, 1e8)
    mean = lambda G: 2 / H * quad(lambda s: s * gamma(G * s), 0, H / 2, epsabs=1e-14, epsrel=1e-10)[0]
    return brentq(lambda G: mean(G) - U, 1e5, 1e9)


def test_isothermal_cross_wlf_gradient():

    """T = T_melt everywhere, no heating: the pressure gradient in the developed melt is that of the slit of a Cross-WLF melt, from the exact integration."""

    exact = exact_cross_gradient()
    filling, mesh = slit(0.014, 12, T_mold=230.0, heating=False)
    run_to(filling, 0.010)
    g = -midline_gradient(filling, 0.003, 0.007)
    T = temperature(filling)
    print(f"   dp/dx {g / 1e6:.3f} MPa/m, exact {exact / 1e6:.3f} ({g / exact - 1:+.2%}); T in [{T.min():.4f}, {T.max():.4f}]")
    assert abs(g / exact - 1) < 0.02
    assert T.min() > 229.99 and T.max() < 230.01


def test_adiabatic_melt_keeps_its_temperature_at_the_front():

    """Adiabatic walls, no heating: the temperature stays T_melt, also at the front where the melt meets the air (the conductivity and the convection of the
    air must not cool it)."""

    filling, mesh = slit(0.012, 8, T_mold=230.0, heating=False, adiabatic=True)
    run_to(filling, 0.008)
    T = temperature(filling)
    melt = filling.ls.phi > 0.9
    print(f"   T in the melt [{T[melt].min():.5f}, {T[melt].max():.5f}]")
    assert np.abs(T[melt] - 230.0).max() < 0.05


def test_cooling_melt_against_hele_shaw():

    """Cold walls (50 C) and viscous heating: the melt cools along the walls and the pressure gradient grows. HeleShawFilling, the lubrication model with
    T(z) in the gap, gives the gradient at the same station (5 to 8 mm) when the front is at 11 mm: the same within 5 % (the first 2 to 5 mm near the gate
    differ by 7 %: the entrance of the parabolic profile and of the temperature, which the lubrication model does not have)."""

    L_strip, x_front = 0.014, 0.011
    mesh = Mesh()
    mesh.generate2DMesh((L_strip, 0.02), (56, 2), ElementType.quadrilateral, order=1)
    hs = HeleShawFilling(mesh, H, LAW, T=230.0)
    hs.setThermal(230.0, 50.0, RHO, CP, K, cells=20, viscous_heating=True)
    hs.addGate(mesh.boundary_edges(lambda x, y: x < 1e-12), U * H * 0.02)
    hs.fill(t_end=x_front / U, progress=False)
    xs = np.unique(np.round(hs.xy[:, 0], 12))
    mean = np.array([hs.p[np.abs(hs.xy[:, 0] - x) < 1e-12].mean() for x in xs])
    g_hs = (np.interp(0.008, xs, mean) - np.interp(0.005, xs, mean)) / 0.003

    filling, mesh = slit(L_strip, 12, T_mold=50.0, heating=True)
    run_to(filling, x_front)
    g = midline_gradient(filling, 0.005, 0.008)
    T = temperature(filling)
    print(f"   dp/dx {g / 1e6:.2f} MPa/m, Hele-Shaw {g_hs / 1e6:.2f} ({g / g_hs - 1:+.2%}); T up to {T.max():.1f}, down to {T.min():.1f}")
    assert abs(g / g_hs - 1) < 0.05
    assert abs(g) > 1.5 * exact_cross_gradient()                                # the cooling doubles the gradient


def dissipation(filling):

    """Integral of the viscous dissipation mu gamma_dot^2 over the domain at the present state, from the velocity, the temperature and phi."""

    disc = filling.ls.disc
    state = filling.model.layout.split(np.array(filling.model._state()))
    grad = disc.gradient(np.asarray(state['u']))                              # (nel, ngp, 2, 2): d u_k / d x_a
    eps = 0.5 * (grad + np.swapaxes(grad, -1, -2))
    gamma2 = 2.0 * np.einsum('egab,egab->eg', eps, eps)
    T, phi = disc.interpolate(np.asarray(state['T'])), disc.interpolate(np.asarray(state['phi']))
    law = MeltAirViscosity(LAW, 1e-3, reference=MU0_230)
    mu = np.asarray(law(jnp.asarray(gamma2), jnp.asarray(T), jnp.asarray(phi)))
    return float(np.einsum('eg,eg->', disc.detJw, mu * gamma2))


def test_viscous_heating_energy():

    """Adiabatic walls with heating: the energy stored, integral of rho Cp (T - T_melt) over the domain, is the time integral of the dissipation
    (implicit Euler: the sum of Phi dt of the end of each step); what leaves through the gate and the vent is nothing here (T = T_melt at the gate)."""

    filling, mesh = slit(0.012, 8, T_mold=230.0, heating=True, adiabatic=True)
    disc = filling.ls.disc
    heat, last, dt_total = 0.0, 0.0, 0.0
    while front_mean(filling) < 0.008:
        t0 = filling.t
        filling.step()
        heat += dissipation(filling) * (filling.t - t0)
    T = temperature(filling)
    stored = RHO * CP * float(np.einsum('eg,eg->', disc.detJw, disc.interpolate(T - 230.0)))
    print(f"   stored {stored:.4g} J/m, dissipated {heat:.4g} J/m ({stored / heat - 1:+.2%}), T up to {T.max():.2f}")
    assert abs(stored / heat - 1) < 0.05


if __name__ == "__main__":
    tests = [test_isothermal_cross_wlf_gradient, test_adiabatic_melt_keeps_its_temperature_at_the_front, test_cooling_melt_against_hele_shaw,
             test_viscous_heating_energy]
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
