"""Block 8 of docs/PLAN_LIMITACIONES.md: the Hele-Shaw filling. The frozen layer by the fraction of each cell (the 2 % of noise of the peak pressure
from cycle to cycle was not due to the batches of the front), and cp(T) and k(T) of the melt.

Run from the project root:  python Test/test_hele_shaw_limits.py
"""

import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Physics.HeleShaw import HeleShawFilling, _thermal_kernel
from Source.Physics.Rheology import Cross
from Source.enums import ElementType
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.ERROR)

RHO, CP, K, T_MELT, GAP = 1000.0, 2000.0, 0.2, 230.0, 2e-3
LAW = Cross(4565.0, 1.778e4, 0.2619)


def plate(T_mold, batch=0.1, smooth=False, cells=12, nx=12):

    """A plate of 30 x 10 x 2 mm filled in 0.4 s through the whole left edge; returns the peak pressure of the filling and its steps."""

    mesh = Mesh()
    mesh.generate2DMesh((0.03, 0.01), (nx, 4), ElementType.quadrilateral)
    fill = HeleShawFilling(mesh, GAP, LAW, T=T_MELT)
    fill.setThermal(T_MELT, T_mold, RHO, CP, K, htc=5000.0, T_noflow=120.0, cells=cells, smooth_freeze=smooth)
    fill.addGate(mesh.boundary_edges(lambda x, y: x < 1e-9), float(np.sum(fill.volume)) / 0.4)
    history = fill.fill(progress=False, batch=batch)
    return max(row[2] for row in history), len(history)


def roughness(values):
    second = values[2:] - 2 * values[1:-1] + values[:-2]
    return float(np.max(np.abs(second)) / np.mean(values))


def test_the_peak_pressure_does_not_jump_when_a_cell_freezes():

    """Sweeping the mold temperature from 40 to 64 C the peak pressure of a plate falls steadily. With the frozen layer cut by whole cells it goes
    down in steps of 1.2 % and even up (every cell that freezes changes S at once); with the fraction of each cell it falls linearly, -0.15 % per
    kelvin. The batches of the front are not the cause: the pressure is the same with batch 0, 0.1 and 0.5."""

    molds = [40.0 + 3.0 * k for k in range(9)]
    by_cell = np.array([plate(T)[0] for T in molds])
    smooth = np.array([plate(T, smooth=True)[0] for T in molds])
    print(f"   rugosidad de la presion maxima con el barrido del molde: por celda {roughness(by_cell):.2%}, por fraccion de celda {roughness(smooth):.3%}")
    print(f"   saltos entre vecinos (%): por celda {np.round(np.diff(by_cell) / by_cell.mean() * 100, 2).tolist()}, "
          f"por fraccion {np.round(np.diff(smooth) / smooth.mean() * 100, 2).tolist()}")
    assert roughness(by_cell) > 0.02 and np.any(np.diff(by_cell) > 0)
    assert roughness(smooth) < 5e-4 and np.all(np.diff(smooth) < 0)
    assert np.max(np.abs(smooth / by_cell - 1)) < 0.03                       # the same physics: the steps are around the smooth curve

    for T in (46.0, 52.0):
        peaks = [plate(T, batch=b, smooth=True)[0] for b in (0.0, 0.1, 0.5)]
        assert max(peaks) / min(peaks) - 1 < 1e-9, peaks


def test_the_default_cut_is_the_one_of_before():

    """smooth_freeze=False is the cut by cell as it was: the peak pressures at T_mold = 40, 43, 46 C (MPa, recorded before the change)."""

    for T, before in ((40.0, 1.8868), (43.0, 1.9084), (46.0, 1.9084)):
        assert abs(plate(T)[0] / 1e6 - before) < 1.5e-4, T


def test_the_cut_by_fraction_against_the_exact_slab():

    """A slab of Newtonian melt (eta = 1) whose temperature falls linearly from the mid-plane to the wall: it flows up to z_f where it reaches T_noflow,
    S = 2 z_f^3 / (3 eta) per unit pressure gradient. The fraction of each cell follows z_f continuously (the error is that of the cell, falling
    with the cells); the cut by whole cells jumps by one cell of the slab every time the front crosses a cell centre."""

    import jax.numpy as jnp
    law = lambda g2, T: 1.0 + 0.0 * g2
    T_c, T_flow, b = 200.0, 120.0, 1.0
    errors = {}

    for cells in (12, 24, 48):
        edges = np.linspace(0.0, 1.0, cells + 1)
        centre = 0.5 * (edges[:-1] + edges[1:])
        results = {}
        for smooth in (False, True):
            kernel = _thermal_kernel(law, edges, T_flow, smooth)
            S = []
            fronts = np.linspace(0.3, 0.9, 241)
            for z_f in fronts:
                T_w = T_c - (T_c - T_flow) / z_f                                   # T(z) = T_c - (T_c - T_w) z, T(z_f) = T_noflow
                Tc = (T_c - (T_c - T_w) * centre * b)[None, :]
                out = kernel(jnp.array([b]), jnp.array([1.0]), jnp.asarray(Tc), jnp.zeros((1, cells, 2)), jnp.zeros((1, cells), dtype=bool))
                S.append(float(out[0][0]))
            results[smooth] = (np.array(S), 2.0 * fronts ** 3 / 3.0)
        S_cell, exact = results[False]
        S_frac, _ = results[True]
        errors[cells] = np.max(np.abs(S_frac / exact - 1))
        jump_cell, jump_frac = np.max(np.abs(np.diff(S_cell / exact))), np.max(np.abs(np.diff(S_frac / exact)))      # change of S / exact between fronts
        print(f"   {cells} celdas: error del corte por fraccion {errors[cells]:.2%}, por celda {np.max(np.abs(S_cell / exact - 1)):.2%}; "
              f"mayor cambio de S / exacto entre frentes vecinos (0.0025 de b): por celda {jump_cell:.2%}, por fraccion {jump_frac:.2%}")
        assert jump_cell > 3.0 * jump_frac and jump_frac < 0.03
        assert errors[cells] < {12: 0.07, 24: 0.04, 48: 0.02}[cells]

    assert errors[48] < 0.5 * errors[12]


def test_cp_and_k_of_the_temperature_against_the_line_method():

    """The half gap that cools against the wall at 40 C with cp(T) = 2000 (1 + 0.004 (T - 25)) and k(T) = 0.2 (1 + 0.004 (T - 25)): against the method
    of lines of the same equation on 400 cells (solve_ivp, BDF), converging with the cells and the step; and the heat content of the cavity
    (rho integral of cp) against the exact enthalpy of that solution."""

    cp = lambda T: CP * (1.0 + 0.004 * (T - 25.0))
    kt = lambda T: K * (1.0 + 0.004 * (T - 25.0))
    T_w, b = 40.0, 0.5 * GAP

    def cooled(cells, dt, times, cpf=cp, kf=kt):
        mesh = Mesh()
        mesh.generate2DMesh((0.004, 0.004), (2, 2), ElementType.quadrilateral)
        fill = HeleShawFilling(mesh, GAP, LAW, T=T_MELT)
        fill.setThermal(T_MELT, T_w, RHO, cpf, kf, htc=None, T_noflow=None, cells=cells, viscous_heating=False)
        fill.fill_factor[:] = 1.0
        out = []
        for t in times:
            fill.cool(t - fill.time, dt)
            out.append((fill.T[0].copy(), fill.cavity_energy()))
        return out

    def line_method(n, times):
        h = b / n

        def rhs(t, T):
            kk = kt(T)
            flux = np.zeros(n + 1)
            flux[1:n] = -2 * kk[1:] * kk[:-1] / (kk[1:] + kk[:-1]) * (T[1:] - T[:-1]) / h
            flux[n] = -kk[-1] * (T_w - T[-1]) / (0.5 * h)
            return -(flux[1:] - flux[:-1]) / h / (RHO * cp(T))

        return solve_ivp(rhs, (0.0, times[-1]), np.full(n, T_MELT), t_eval=times, method='BDF', rtol=1e-10, atol=1e-10).y.T

    times = [0.5, 1.0, 2.0, 4.0]
    reference = line_method(400, times)
    enthalpy = lambda T: RHO * CP * (T + 0.004 * (T ** 2 / 2.0 - 25.0 * T))
    area = 0.004 * 0.004
    worst = {}

    for cells, dt in ((12, 0.05), (24, 0.025), (24, 0.00625)):
        out = cooled(cells, dt, times)
        z, zr = (np.arange(cells) + 0.5) / cells, (np.arange(400) + 0.5) / 400
        error = np.array([np.max(np.abs(T - np.interp(z, zr, r))) for (T, _), r in zip(out, reference)])
        energy = np.array([E / (area * b * np.mean(enthalpy(r))) - 1.0 for (_, E), r in zip(out, reference)])
        worst[(cells, dt)] = error
        print(f"   {cells} celdas, dt {dt}: error maximo de T (K) {np.round(error, 3).tolist()}; energia de la cavidad frente a la entalpia exacta {np.round(energy, 5).tolist()}")
        if (cells, dt) == (24, 0.00625):
            assert np.max(error) < 0.3 and np.max(np.abs(energy)) < 1e-3, (error, energy)

    assert np.all(worst[(24, 0.025)] < worst[(12, 0.05)]), (worst[(24, 0.025)], worst[(12, 0.05)])
    assert np.all(worst[(24, 0.00625)] <= worst[(24, 0.025)] + 1e-3), (worst[(24, 0.00625)], worst[(24, 0.025)])

    # a function that is constant is the number; only one of them as a function works too
    number = cooled(12, 0.05, [1.0], cpf=CP, kf=K)[0]
    constant = cooled(12, 0.05, [1.0], cpf=lambda T: CP + 0.0 * T, kf=lambda T: K + 0.0 * T)[0]
    only_k = cooled(12, 0.05, [1.0], cpf=CP, kf=lambda T: K + 0.0 * T)[0]
    assert np.max(np.abs(number[0] - constant[0])) < 1e-10 and abs(number[1] / constant[1] - 1) < 1e-4
    assert np.max(np.abs(number[0] - only_k[0])) < 1e-10


def test_fiber_orientation_in_jax_equals_numpy_and_is_faster():

    """The Folgar-Tucker advance in jax (the same Runge-Kutta, jit, states padded to a power of two) against the numpy one, for the three closures and
    with and without interaction (C_I): round-off. With many states and substeps (a part of 10^4 nodes with 20 cells across the gap is 2 10^5 tensors) it
    takes a fraction of the time."""

    import time
    from Source.Physics.FiberOrientation import FolgarTucker, velocity_gradient_shear

    rng = np.random.default_rng(5)
    n = 700
    raw = rng.normal(size=(n, 3, 3))
    A = np.einsum('nij,nkj->nik', raw, raw)                                     # random symmetric positive states, trace 1
    A /= np.trace(A, axis1=1, axis2=2)[:, None, None]
    L = velocity_gradient_shear(rng.normal(size=(n, 3)), rng.normal(size=(n, 3)), rng.uniform(0.0, 300.0, n))
    L += 20.0 * rng.normal(size=(n, 3, 3))                                       # and a general velocity gradient
    for closure in ('linear', 'quadratic', 'hybrid'):
        for C_I in (0.0, 0.05):
            reference = FolgarTucker(15.0, C_I=C_I, closure=closure, max_strain=0.2, jit=False).advance(A, L, 0.01)
            jitted = FolgarTucker(15.0, C_I=C_I, closure=closure, max_strain=0.2, jit=True).advance(A, L, 0.01)
            # relative: the linear closure without interaction diverges for these non-physical states (|A| up to 50) and amplifies round-off
            assert np.max(np.abs(jitted - reference) / np.maximum(1.0, np.abs(reference))) < 1e-12, (closure, C_I)

    states = 20000
    A2 = np.broadcast_to(np.eye(3) / 3.0, (states, 3, 3)).copy()
    L2 = velocity_gradient_shear(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), rng.uniform(0.0, 400.0, states))
    times = {}
    for jit in (False, True, True):                                              # the second jax call is without compilation
        start = time.perf_counter()
        FolgarTucker(20.0, C_I=0.1, max_strain=0.2, jit=jit).advance(A2, L2, 0.01)
        times.setdefault(jit, []).append(time.perf_counter() - start)
    print(f"   {states} estados, dt 0.01: numpy {times[False][0]:.2f} s, jax {times[True][1]:.2f} s ({times[True][0]:.2f} s la primera vez, con la compilacion)")
    assert times[True][1] < 0.5 * times[False][0]

    # a closure that is a function runs in numpy whatever jit says
    custom = FolgarTucker(15.0, closure=lambda A: np.einsum('...ij,...kl->...ijkl', A, A), jit=True)
    assert custom.closure_name is None and not custom._use_jax(10 ** 9)


if __name__ == "__main__":
    tests = [test_the_peak_pressure_does_not_jump_when_a_cell_freezes, test_the_default_cut_is_the_one_of_before,
             test_the_cut_by_fraction_against_the_exact_slab, test_cp_and_k_of_the_temperature_against_the_line_method,
             test_fiber_orientation_in_jax_equals_numpy_and_is_faster]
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
