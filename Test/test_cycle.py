"""The injection cycle on a mold (Source/Physics/Cycle.py, Mold.rest): cooling until the part can be ejected, the mold open, the next shot,
until the periodic state. Against an independent integration of the same cycles in 1D (finite volumes with solve_ivp and events), the energy
balance of every cycle (round-off) and of the periodic state, the limits of a mold that conducts very much (the constant wall of the cooling
without a mold) and very little, and the cycles of a real filling.

Run from the project root:  python -u Test/test_cycle.py
"""

import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Physics.HeleShaw import HeleShawFilling
from Source.Physics.Mold import Mold
from Source.Physics.Cycle import MoldCycle
from Source.Physics.Rheology import Cross
from Source.enums import ElementType

START = time.perf_counter()
RHO_M, CP_M, K_M = 1000.0, 2000.0, 0.2
RHO_S, CP_S, K_S = 7800.0, 460.0, 30.0
T_MELT, T_COOLANT, T_EJECT = 230.0, 40.0, 100.0
H_CHANNEL, H_AIR, T_AIR = 2000.0, 15.0, 25.0
GAP, HTC = 2e-3, 3000.0
LAW = Cross(4565.0, 1.778e4, 0.2619)


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def prefilled(nx=2, ny=2, length=0.004, width=0.004):

    """A cavity already full at T_melt (a cycle with no flow): the cycle is then the cooling and the open mold."""

    mesh = Mesh()
    mesh.generate2DMesh((length, width), (nx, ny), ElementType.quadrilateral)
    fill = HeleShawFilling(mesh, GAP, LAW, T=T_MELT)
    x = np.linspace(0.0, 1.0, 25)
    fill.setThermal(T_MELT, T_COOLANT, RHO_M, CP_M, K_M, htc=HTC, T_noflow=None, cells=24, edges=1.0 - (1.0 - x) ** 2, viscous_heating=False)
    fill.fill_factor[:] = 1.0
    return fill


def block(depth, nz, nx=2, ny=2, length=0.004, width=0.004, rho=RHO_S, cp=CP_S, k=K_S, h_channel=H_CHANNEL):
    mold_mesh = Mesh()
    mold_mesh.generate3DMesh((length, width, depth), (nx, ny, nz), ElementType.hexahedron, origin=(0.0, 0.0, -depth))
    top = mold_mesh.boundary_faces(lambda x, y, z: z > -1e-9)
    bottom = mold_mesh.boundary_faces(lambda x, y, z: z < -depth + 1e-9)
    return Mold(mold_mesh, rho, cp, k, T0=T_COOLANT).addConvection(bottom, h_channel, T_COOLANT).setInterface(top)


def reference_cycles(depth, cycles, t_open, n_melt=120, n_mold=300, rho=RHO_S, cp=CP_S, k=K_S, h_channel=H_CHANNEL):

    """The same cycles in 1D by finite volumes (solve_ivp): the cooling of the half gap on the mold until its centre reaches T_EJECT (an event), the
    mold open for t_open with convection to the air, a fresh melt. Returns, per cycle, the cooling time and the mean surface temperature of the mold
    at its start."""

    b = GAP / 2
    dx = b / n_melt
    z = depth * np.linspace(0, 1, n_mold + 1) ** 1.5
    dz = np.diff(z)
    Cs = np.zeros(n_mold + 1)
    Cs[:-1] += 0.5 * rho * cp * dz
    Cs[1:] += 0.5 * rho * cp * dz
    gs = k / dz
    g_c = 1.0 / (0.5 * dx / K_M + 1.0 / HTC)
    Cm = RHO_M * CP_M * dx
    N = n_melt + n_mold + 1
    C = np.concatenate([np.full(n_melt, Cm), Cs])

    def rhs_closed(_, T):
        Tm, Ts = T[:n_melt], T[n_melt:]
        dT = np.zeros(N)
        f = (K_M / dx) * (Tm[1:] - Tm[:-1])
        dT[:n_melt - 1] += f
        dT[1:n_melt] -= f
        c = g_c * (Tm[-1] - Ts[0])
        dT[n_melt - 1] -= c
        dT[n_melt] += c
        fs = gs * (Ts[1:] - Ts[:-1])
        dT[n_melt:-1] += fs
        dT[n_melt + 1:] -= fs
        dT[-1] += h_channel * (T_COOLANT - Ts[-1])
        return dT / C

    def rhs_open(_, Ts):
        dT = np.zeros(n_mold + 1)
        fs = gs * (Ts[1:] - Ts[:-1])
        dT[:-1] += fs
        dT[1:] -= fs
        dT[-1] += h_channel * (T_COOLANT - Ts[-1])
        dT[0] += H_AIR * (T_AIR - Ts[0])
        return dT / Cs

    def eject(_, T):
        return T[0] - T_EJECT
    eject.terminal, eject.direction = True, -1

    Ts = np.full(n_mold + 1, T_COOLANT)
    out = []
    for _ in range(cycles):
        start = Ts[0]
        T0 = np.concatenate([np.full(n_melt, T_MELT), Ts])
        sol = solve_ivp(rhs_closed, (0.0, 600.0), T0, method='BDF', events=eject, rtol=1e-8, atol=1e-8)
        t_cool = sol.t[-1]
        Ts = sol.y[n_melt:, -1]
        Ts = solve_ivp(rhs_open, (0.0, t_open), Ts, method='BDF', rtol=1e-8, atol=1e-8).y[:, -1]
        out.append((t_cool, start))
    return np.array(out)


def test_cycles_against_1d():

    """A steel block 20 mm deep with a cooling plane at its far face (h = 2000 W/m2K, coolant at 40 C) under a 2 mm gap at 230 C ejected at a core
    temperature of 100 C, the mold open 3 s (h = 15 to the air at 25 C): 8 cycles from the mold at 40 C against the 1D finite-volume integration,
    the cooling time of every cycle within 3 % and the temperature of the mold surface at the start of the cycle within 0.4 C; every cycle
    balances its energy (the change of the content of the mold = heat in - heat out - heat to the air) to 1e-9 of the heat of the melt (the content of the mold is much larger than what it exchanges: round-off 1e-11)."""

    depth, cycles, t_open = 0.02, 8, 3.0
    mold = block(depth, 80)
    cycle = MoldCycle(prefilled, mold, T_EJECT, t_open=t_open, dt_cool=0.02, dt_open=0.1)
    for _ in range(cycles):
        cycle.run_cycle()
    ref = reference_cycles(depth, cycles, t_open)
    t_cool = np.array([r['t_cool'] for r in cycle.history])
    start = np.array([r['surface_start_mean'] for r in cycle.history])
    e_t = np.max(np.abs(t_cool / ref[:, 0] - 1.0))
    e_s = np.max(np.abs(start - ref[:, 1]))
    balance = max(r['balance'] for r in cycle.history)
    note(f"cooling times {np.array2string(t_cool, precision=3)} against {np.array2string(ref[:, 0], precision=3)}; surface at the start "
         f"{start[-1]:.2f} against {ref[-1, 1]:.2f} C; errors {e_t:.1e}, {e_s:.2f} C; balance {balance:.1e}")
    assert e_t < 0.03 and e_s < 0.4 and balance < 1e-9


def test_periodic_state():

    """The same cycles until the mold at the start of the cycle changes by less than 0.01 C: the drift falls from cycle to cycle (the ratio of
    the last ones is that of a decaying mode, below 1), the periodic state is reached before 60 cycles with the surface above the coolant, and in
    it the mold gives away what it takes (the change of its energy over a cycle is below 5e-3 of the heat of the melt; the mode decays by 0.78 per cycle)."""

    mold = block(0.02, 80)
    cycle = MoldCycle(prefilled, mold, T_EJECT, t_open=3.0, dt_cool=0.02, dt_open=0.1)
    history = cycle.run(max_cycles=60, tol=0.01)
    last = history[-1]
    drift = np.array([r['drift'] for r in history[1:]])
    ratios = drift[1:] / drift[:-1]
    note(f"{len(history)} cycles, converged: {cycle.converged}; the surface at the start {last['surface_start_mean']:.2f} C; cooling {last['t_cool']:.3f} s; "
         f"drift ratios of the last ones {np.array2string(ratios[-3:], precision=3)}; energy change of the last cycle {abs(last['energy_change']) / last['heat_in']:.1e} "
         f"of the heat in")
    assert cycle.converged and last['surface_start_mean'] > T_COOLANT + 1.0 and np.all(ratios[-3:] < 1.0)
    assert abs(last['energy_change']) / last['heat_in'] < 5e-3


def test_limits_of_the_mold():

    """One cycle on a mold that conducts very much (a thick copper-like block with strong cooling) cools the part as the constant wall of the
    cooling without a mold (the wall held at the coolant temperature) within 3 %, one on a poor conductor (k = 1) takes at least 20 % longer: the
    wall temperature rises with what the mold cannot take away."""

    fill = prefilled()
    fill.cool(600.0, 0.02, until=lambda f: float(np.max(f.T[:, 0])) <= T_EJECT)
    constant = fill.time
    out = {}
    for name, kw in (('conductor', dict(k=400.0, rho=8900.0, cp=385.0, h_channel=1e5)), ('poor', dict(k=1.0, rho=1500.0, cp=1000.0, h_channel=H_CHANNEL))):
        mold = block(0.02, 80, **kw)
        cycle = MoldCycle(prefilled, mold, T_EJECT, t_open=1.0, dt_cool=0.02)
        out[name] = cycle.run_cycle()['t_cool']
    note(f"cooling time with the wall at the coolant temperature {constant:.3f} s, on the conducting mold {out['conductor']:.3f} s, on the poor one {out['poor']:.3f} s")
    assert abs(out['conductor'] / constant - 1.0) < 0.03 and out['poor'] > 1.2 * constant


def real_filling():
    mesh = Mesh()
    mesh.generate2DMesh((0.03, 0.01), (12, 4), ElementType.quadrilateral)
    fill = HeleShawFilling(mesh, GAP, LAW, T=T_MELT)
    fill.setThermal(T_MELT, T_COOLANT, RHO_M, CP_M, K_M, htc=5000.0, T_noflow=120.0, cells=12, smooth_freeze=True)
    fill.addGate(mesh.boundary_edges(lambda x, y: x < 1e-9), float(np.sum(fill.volume)) / 0.4)
    return fill


def test_cycles_with_filling():

    """Cycles of a real filling (a plate 30 x 10 x 2 mm in 0.4 s, Cross-WLF melt) on a steel block 10 mm deep: the mold warms from cycle to cycle,
    so the surface at the start rises (monotonic) and the peak pressure falls from cycle to cycle (monotonic, and smooth to 0.5 %: with the frozen layer
    cut by whole cells it went up and down by steps of 1.2 %, the 2 % of noise that was blamed on the batches of the front), the cooling time grows,
    the plate is never a short shot, every cycle is ejected, balances its energy to 1e-9 and the drift of the mold falls."""

    mold_mesh = Mesh()
    mold_mesh.generate3DMesh((0.03, 0.01, 0.01), (12, 4, 20), ElementType.hexahedron, origin=(0.0, 0.0, -0.01))
    top = mold_mesh.boundary_faces(lambda x, y, z: z > -1e-9)
    bottom = mold_mesh.boundary_faces(lambda x, y, z: z < -0.01 + 1e-9)
    mold = Mold(mold_mesh, RHO_S, CP_S, K_S, T0=T_COOLANT).addConvection(bottom, H_CHANNEL, T_COOLANT).setInterface(top)
    cycle = MoldCycle(real_filling, mold, T_EJECT, t_open=3.0, dt_cool=0.05, dt_open=0.25)
    history = cycle.run(max_cycles=6, tol=0.01)
    pressure = np.array([r['peak_pressure'] for r in history])
    surface = np.array([r['surface_start_mean'] for r in history])
    drift = np.array([r['drift'] for r in history[1:]])
    note(f"{len(history)} cycles: peak pressure {np.array2string(pressure / 1e6, precision=3)} MPa, surface at the start {np.array2string(surface, precision=2)} C, "
         f"cooling {np.array2string(np.array([r['t_cool'] for r in history]), precision=2)} s, drift {np.array2string(drift, precision=2)} C")
    assert np.all(np.diff(surface) > 0) and pressure[-1] < pressure[0] and not any(r['short_shot'] for r in history)
    assert np.all(np.diff(pressure) < 0), pressure
    assert np.max(np.abs(pressure[2:] - 2 * pressure[1:-1] + pressure[:-2])) / pressure.mean() < 5e-3, pressure
    assert all(r['ejected'] and r['balance'] < 1e-9 for r in history) and np.all(np.diff(drift) < 0)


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
