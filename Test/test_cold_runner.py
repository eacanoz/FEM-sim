"""Cold runner for the Hele-Shaw filling (Source/Physics/Runners.py, HeleShawFilling.addRunners(cold=True)): the temperature across the
radius of every tube. Exact or independent references: the tube through the bore that its frozen layer leaves (Newtonian and power law,
with the dissipation q G), conduction in a stagnant tube against the Bessel series, the Graetz problem (Poiseuille flow, wall at a fixed
temperature) against a marching integration of the equation with solve_ivp, the adiabatic tube (T_out - T_in = G L / rho cp), a runner
whose wall is at the melt temperature against the hot runner, and a filling whose cold gate freezes off. Each test prints its progress.

Run from the project root:  python -u Test/test_cold_runner.py
"""

import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0, j1, jn_zeros

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Physics.HeleShaw import HeleShawFilling
from Source.Physics.Rheology import Cross
from Source.Physics.Runners import RunnerSystem, _tube_kernel
from Source.enums import ElementType

START = time.perf_counter()
MU, K, N = 1000.0, 5000.0, 0.35
RHO, CP, KT = 1000.0, 2000.0, 0.2                    # melt: rho cp = 2e6 J/m3K, alpha = 1e-7 m2/s
ALPHA = KT / (RHO * CP)


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def newtonian(g2, T):
    return MU + 0 * g2 + 0 * T


def power_law(g2, T):
    return K * (g2 + 1e-30) ** ((N - 1) / 2) + 0 * T


def refined(cells):
    x = np.linspace(0.0, 1.0, cells + 1)
    return 1.0 - (1.0 - x) ** 2


def cold_system(law, diameter, length, divisions, Q, T_melt=230.0, T_wall=50.0, htc=None, T_noflow=None, cells=24, heating=False, edges=None):

    """A straight cold tube of `divisions` elements bound to a dummy cavity: the system with its state set to carry melt."""

    rs = RunnerSystem()
    a = rs.addNode((0.0, 0.0, 0.0))
    rs.addSegment(a, (length, 0.0, 0.0), diameter, divisions=divisions)
    rs.setInlet(a, Q)
    spec = dict(law=law, T_melt=T_melt, T_wall=T_wall, htc=htc, rho=RHO, rhocp=RHO * CP, k=KT, T_noflow=T_noflow,
                edges=refined(cells) if edges is None else edges, heating=heating)
    rs.bind(np.zeros((1, 2)), None, cold=spec)
    rs.tube_carry = np.ones(len(rs.tube_d), dtype=bool)
    return rs


def test_bore():

    """The tube with its outer cells frozen flows as a tube of the radius that is left (no-slip at the frozen layer): Newtonian
    pi R_e^4 G / (8 mu) and power law pi n / (3n + 1) R_e^3 (R_e G / 2K)^(1/n), exact; the cell flows add up to q, the dissipation of the
    cells to q G, dq/dG = S for the Newtonian tube."""

    edges = np.linspace(0.0, 1.0, 21)
    R, G = 2e-3, 3e6
    T = np.full((1, 20), 230.0)
    T[0, 15:] = 20.0                                                         # frozen: 5 cells of 20 -> R_e = 0.75 R
    Re = 0.75 * R
    out = {}
    for name, law, exact, dq_exact in (
            ('newtonian', newtonian, np.pi * Re ** 4 * G / (8 * MU), np.pi * Re ** 4 / (8 * MU)),
            ('power law', power_law, np.pi * N / (3 * N + 1) * Re ** 3 * (Re * G / (2 * K)) ** (1 / N), None)):
        kernel = _tube_kernel(law, edges, 100.0)
        q, dq, flow, heat = (np.asarray(v) for v in kernel(np.array([R]), np.array([G]), T))
        dissipation = float(np.sum(heat[0] * np.pi * R ** 2 * np.diff(edges ** 2)))
        out[name] = (abs(q[0] / exact - 1), abs(flow.sum() / q[0] - 1), abs(dissipation / (q[0] * G) - 1),
                     0.0 if dq_exact is None else abs(dq[0] / dq_exact - 1), float(np.max(np.abs(flow[0, 15:]))))
    note("; ".join(f"{k}: q {v[0]:.1e}, cell flows {v[1]:.1e}, dissipation {v[2]:.1e}, dq/dG {v[3]:.1e}, frozen cells' flow {v[4]:.0e}"
                   for k, v in out.items()))
    assert all(max(v[:4]) < 1e-5 and v[4] == 0.0 for v in out.values()) and max(out['newtonian'][:4]) < 1e-14


def test_conduction():

    """A tube at rest, melt at 230 °C, wall at 50 °C: the centre and the mean temperature against the Bessel series
    theta = sum 2 J0(l r / R) / (l J1(l)) exp(-l^2 alpha t / R^2), at alpha t / R^2 = 0.05 and 0.2 (40 cells, 400 steps)."""

    R = 3e-3
    rs = cold_system(newtonian, 2 * R, 0.05, 1, 1e-6, cells=40)
    rs.tube_q = np.zeros(1); rs.cell_flow = np.zeros_like(rs.T); rs.cell_heat = np.zeros_like(rs.T)
    lam = jn_zeros(0, 60)
    mid = 0.5 * (rs.edges[1:] + rs.edges[:-1])
    areas = np.diff(rs.edges ** 2)
    t_end = 0.2 * R ** 2 / ALPHA
    n_steps, errors, t = 400, [], 0.0
    marks = {0.05: None, 0.2: None}
    dt = t_end / n_steps
    for _ in range(n_steps):
        rs.advance_temperature(dt)
        t += dt
        for tau in marks:
            if marks[tau] is None and ALPHA * t / R ** 2 >= tau - 1e-12:
                marks[tau] = rs.T[0].copy()
    for tau, T in marks.items():
        centre_exact = 50 + 180 * np.sum(2 / (lam * j1(lam)) * np.exp(-lam ** 2 * tau))
        mean_exact = 50 + 180 * np.sum(4 / lam ** 2 * np.exp(-lam ** 2 * tau))
        e_c = abs(T[0] - centre_exact) / 180
        e_m = abs(float(T @ areas) - mean_exact) / 180
        errors += [e_c, e_m]
    note(f"centre and mean temperature at alpha t / R^2 = 0.05 and 0.2: errors {errors[0]:.1e}, {errors[1]:.1e}, {errors[2]:.1e}, "
         f"{errors[3]:.1e} of the step")
    assert max(errors) < 5e-3


def graetz_reference(R, u_mean, z, T_melt, T_wall, cells=600):

    """The mixing-cup temperature at the positions z of Poiseuille flow with the wall at T_wall (marching integration of the equation
    u dT/dz = alpha (1/r) d(r dT/dr)/dr on a fine grid of control volumes, solve_ivp BDF)."""

    edges = np.linspace(0.0, R, cells + 1)
    rc = 0.5 * (edges[1:] + edges[:-1])
    u = 2.0 * u_mean * (1.0 - (rc / R) ** 2)
    area = edges[1:] ** 2 - edges[:-1] ** 2
    cond = 2.0 * ALPHA * edges[1:-1] / (rc[1:] - rc[:-1])
    wall = 2.0 * ALPHA * R / (R - rc[-1])

    def rhs(_, T):
        flux = cond * (T[1:] - T[:-1])
        dT = np.zeros_like(T)
        dT[:-1] += flux
        dT[1:] -= flux
        dT[-1] += wall * (T_wall - T[-1])
        return dT / (u * area)

    sol = solve_ivp(rhs, (0.0, z[-1]), np.full(cells, float(T_melt)), method='BDF', t_eval=z, rtol=1e-9, atol=1e-9)
    return (sol.y * (u * area)[:, None]).sum(axis=0) / (u * area).sum()


def test_graetz():

    """Poiseuille flow (Newtonian) through 60 elements, wall at 50 °C, melt in at 230 °C, run to steady state: the mixing-cup temperature
    along the tube against the marching integration of the Graetz problem (z alpha / (u R^2) up to 0.1), within 2 % of the step (the steady state of the implicit steps still depends on dt: 1.4 % at a tenth of the residence time, 0.65 % at a twentieth)."""

    R, L, divisions = 3e-3, 0.1, 60
    u_mean = ALPHA * L / (0.1 * R ** 2)
    Q = u_mean * np.pi * R ** 2
    rs = cold_system(newtonian, 2 * R, L, divisions, Q, cells=24)
    G = 8 * MU * Q / (np.pi * R ** 4)
    rs.flow(np.full(divisions, G))
    q, _, flow, heat = rs._kernel_out[0], None, rs._kernel_out[1], rs._kernel_out[2]
    rs.tube_q, rs.cell_flow, rs.cell_heat = np.full(divisions, Q), flow, np.zeros_like(flow)
    residence = np.pi * R ** 2 * L / Q
    for _ in range(400):
        rs.advance_temperature(residence / 20)
    z = (np.arange(divisions) + 0.5) * L / divisions
    mixing = (rs.T * rs.cell_flow).sum(axis=1) / rs.cell_flow.sum(axis=1)
    reference = graetz_reference(R, u_mean, z, 230.0, 50.0)
    error = np.max(np.abs(mixing - reference)) / 180
    note(f"Graetz: outlet {mixing[-1]:.2f} against {reference[-1]:.2f} °C; the largest difference {error:.1e} of the step")
    assert error < 2e-2


def test_adiabatic_heating():

    """An adiabatic tube (htc = 0) with the viscous heating, Newtonian, steady: the mixing-cup temperature rises by G L / (rho cp) =
    the pressure drop over rho cp, exact for the scheme (the dissipation of the cells adds up to q G)."""

    R, L, divisions = 2e-3, 0.08, 8
    Q = 4e-6
    rs = cold_system(newtonian, 2 * R, L, divisions, Q, htc=0.0, heating=True, cells=20)
    G = 8 * MU * Q / (np.pi * R ** 4)
    rs.flow(np.full(divisions, G))
    _, flow, heat = rs._kernel_out
    rs.tube_q, rs.cell_flow, rs.cell_heat = np.full(divisions, Q), flow, heat
    for _ in range(400):
        rs.advance_temperature(0.02)
    mixing_out = float((rs.T[-1] * rs.cell_flow[-1]).sum() / rs.cell_flow[-1].sum())
    expected = 230.0 + G * L / (RHO * CP)
    note(f"temperature at the outlet {mixing_out:.6f} °C against {expected:.6f} (G L / rho cp = {G * L / (RHO * CP):.3f} K)")
    assert abs(mixing_out - expected) < 1e-6 * (expected - 230.0) + 1e-9


def plate_cavity():
    mesh = Mesh()
    mesh.generate2DMesh((0.06, 0.02), (24, 8), ElementType.quadrilateral)
    return mesh


def runner_for(mesh, Q, d_runner=4e-3, d_gate=2e-3):
    rs = RunnerSystem()
    a = rs.addNode((-0.06, 0.01, 0.0))
    b = rs.addSegment(a, (0.0, 0.01, 0.0), d_runner, divisions=30)
    rs.setInlet(a, Q)
    rs.addGate(b, (0.0, 0.01), d_gate, 3e-3)
    return rs


def thermal_filling(T_mold, T_noflow=120.0, H=2e-3):
    law = Cross(4565.0, 1.778e4, 0.2619)
    fill = HeleShawFilling(plate_cavity(), H, law, T=230.0)
    fill.setThermal(230.0, T_mold, RHO, CP, KT, htc=5000.0, T_noflow=T_noflow, cells=10)
    return fill


def test_wall_at_melt_equals_hot():

    """A cold runner whose wall is at the melt temperature (no viscous heating) is the hot runner: the temperature stays at T_melt, the
    inlet pressure along the filling agrees with the hot one to 1e-4 (its table of q(G) is interpolated) and the fill times to 1e-4."""

    Q = 2e-6
    runs = []
    for cold in (False, True):
        fill = thermal_filling(T_mold=50.0)
        rs = runner_for(fill.mesh, Q)
        fill.addRunners(rs, cold=cold, T_wall=230.0, viscous_heating=False)
        h = np.array(fill.fill(progress=False, batch=0.1))
        runs.append((h, fill, rs))
    (h0, f0, _), (h1, f1, r1) = runs
    n = min(len(h0), len(h1))
    dp = np.max(np.abs(h1[:n, 2] / h0[:n, 2] - 1))
    dt = np.nanmax(np.abs(f1.fill_time - f0.fill_time)) / f0.time
    held = np.max(np.abs(r1.T - 230.0))
    note(f"{len(h0)} and {len(h1)} steps; inlet pressure differs {dp:.1e}, fill times {dt:.1e} of the fill; runner temperature kept to {held:.1e} K")
    assert len(h0) == len(h1) and dp < 1e-4 and dt < 1e-4 and held < 1e-9


def test_cold_runner_filling():

    """The same filling with the wall of the runner at 50 °C: the melt cools along the runner and freezes against its wall, the
    pressure is higher than the hot runner's, the melt that reaches the cavity is colder than T_melt (the mixing cup of the gate), and the
    runner conserves its volume (melt volume = Q t)."""

    Q = 2e-6
    out = {}
    for cold in (False, True):
        fill = thermal_filling(T_mold=50.0)
        rs = runner_for(fill.mesh, Q)
        fill.addRunners(rs, cold=cold)
        v0 = fill.melt_volume()
        h = np.array(fill.fill(progress=False, batch=0.1))
        out[cold] = (fill, rs, h, abs(fill.melt_volume() - v0 - Q * fill.time) / (Q * fill.time))
    f1, r1, h1, mass = out[True]
    frozen = float(np.mean(r1.T[:-1] < 120.0))
    p_hot, p_cold = out[False][2][:, 2].max(), h1[:, 2].max()
    note(f"hot runner peak {p_hot / 1e6:.2f} MPa, cold {p_cold / 1e6:.2f} MPa; runner cells below T_noflow {frozen:.2f}; the mean runner "
         f"temperature {float(np.mean(r1.T)):.1f} °C; mass {mass:.1e}; gate inflow at {float(np.nanmin(f1.mean_temperature()[f1.fill_factor > 0])):.1f} °C at least")
    assert mass < 1e-9 and p_cold > p_hot and np.mean(r1.T) < 230.0 - 1.0


def test_freeze_off():

    """A thin gate with a cold wall freezes shut before the cavity is full: a short shot (the filling stops with the cavity short of
    melt and a gate frozen across its bore); the same gate with the wall hot fills."""

    Q = 3e-7
    results = {}
    for T_wall in (50.0, 230.0):
        fill = thermal_filling(T_mold=50.0)
        rs = runner_for(fill.mesh, Q, d_runner=3e-3, d_gate=0.4e-3)
        fill.addRunners(rs, cold=True, T_wall=T_wall)
        try:
            fill.fill(progress=False, batch=0.1)
        except RuntimeError as error:
            note(f"T_wall {T_wall:.0f}: {error}")
        results[T_wall] = (fill.short_shot, float(np.mean(fill.fill_factor)))
    note(f"cold wall: short shot at {results[50.0][0]}, filled {results[50.0][1]:.2f}; hot wall: {results[230.0][0]}, filled {results[230.0][1]:.2f}")
    assert results[50.0][0] is not None and results[50.0][1] < 0.95 and results[230.0][0] is None and results[230.0][1] > 0.999


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}", flush=True)
        except Exception as error:
            import traceback
            traceback.print_exc()
            print(f"FAIL  {name}: {error!r}", flush=True)
            failed.append(name)
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed", flush=True)
    sys.exit(1 if failed else 0)
