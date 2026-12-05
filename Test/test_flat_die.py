"""Flat die with a coat-hanger distributor (Source/Physics/FlatDie.py): reduced curves against the exact fluidities, mass balance,
the Winter-Fritz design against its own theory, a T die against the lubrication solution, temperature shift and the material of the library."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Source.Material import material
from Source.Physics.FlatDie import CoatHanger, FlatDie, local_index
from Source.Physics.Rheology import Arrhenius, Newtonian, PowerLaw
from Source.Physics.Runners import TubeFluidity

K, N = 8000.0, 0.4
LAW = PowerLaw(K, N, gamma_min=1e-6)
B, H, Q = 0.5, 2e-3, 8e-5


def slit_gradient(q, h, K, n):
    """|dp/dz| of a power-law melt: tau_w = K gamma_w^n, gamma_w = 2 q (2n + 1) / (n h^2)."""
    return 2.0 * K * (2 * q * (2 * n + 1) / (n * h ** 2)) ** n / h


def winter_fritz(**options):
    design = CoatHanger(B, H, N)
    die = FlatDie(LAW, 230.0, B, design.radius, design.land, H, lip=(0.025, 8e-4), relaxation=(0.015, 4e-3), **options)
    return design, die


def test_reduced_curves():
    _, die = winter_fritz(nx=10, rows=(4, 2, 2))
    tau = np.array([2e3, 5e4, 3e5])
    q, m = die.slit_curve(tau)
    exact = N / (2 * (2 * N + 1)) * (tau / K) ** (1 / N)                      # q / h^2
    assert np.max(np.abs(q / exact - 1)) < 1e-4
    assert np.max(np.abs(m - 1 / N)) < 1e-3
    Qt, _ = die.tube_curve(tau)
    exact = np.pi * N / (3 * N + 1) * (tau / K) ** (1 / N)                    # Q / R^3
    assert np.max(np.abs(Qt / exact - 1)) < 1e-4


def test_winter_fritz_is_uniform_and_matches_its_pressure():
    design, die = winter_fritz()
    flow = die.solve(Q)
    q = Q / (2 * B)
    width = np.zeros_like(flow.x)
    width[:-1] += 0.5 * np.diff(flow.x)
    width[1:] += 0.5 * np.diff(flow.x)
    assert abs(np.sum(flow.q * width) / (Q / 2) - 1) < 1e-8                    # mass
    assert flow.uniformity(edge=0.03) < 0.005
    expected = (slit_gradient(q, H, K, N) * design.land(0.0) + slit_gradient(q, 4e-3, K, N) * 0.015
                + slit_gradient(q, 8e-4, K, N) * 0.025)
    assert abs(flow.inlet_pressure / expected - 1) < 0.01
    # equal wall shear rates of the manifold and the preland, away from the edge
    away = flow.x_tube < 0.8 * B
    assert np.max(np.abs(flow.rate_tube[away] / flow.rate_slit[away, -1] - 1)) < 0.03


def test_winter_fritz_does_not_depend_on_the_flow_rate():
    _, die = winter_fritz()
    values = [die.solve(f * Q).uniformity(edge=0.03) for f in (0.3, 1.0, 3.0)]
    assert max(values) < 0.006


def test_compact_design_is_uniform_at_its_index():
    design = CoatHanger(B, H, N, ratio=0.6)
    classic = CoatHanger(B, H, N)
    assert design.land(0.0) < 0.8 * classic.land(0.0)
    die = FlatDie(LAW, 230.0, B, design.radius, design.land, H, lip=(0.025, 8e-4), relaxation=(0.015, 4e-3))
    assert die.solve(Q).uniformity(edge=0.05) < 0.006


def test_t_die_matches_lubrication_solution():
    """Newtonian, wide manifold of constant radius and a short narrow land: Q'' = (S_slit / (L S_tube)) Q gives
    q / q_mean = a b cosh(a (b - x)) / sinh(a b)."""
    mu, R, L, h = 500.0, 6e-3, 0.02, 8e-4
    die = FlatDie(Newtonian(mu), 230.0, B, lambda x: R + 0 * x, lambda x: L + 0 * x, h, lip=(1e-4, h), nx=120, rows=(12, 0, 1),
                  edge_refinement=1.0)
    flow = die.solve(Q)
    S_slit = h ** 3 / (12 * mu) / (L + 1e-4)
    S_tube = float(TubeFluidity(Newtonian(mu), 230.0)(R, 1.0))
    a = np.sqrt(S_slit / S_tube)
    exact = a * B * np.cosh(a * (B - flow.x)) / np.sinh(a * B)
    error = np.abs(flow.q / flow.q_mean - exact)
    assert np.max(error[flow.x > 2 * L]) < 0.002
    # at the centre the 2D slit sees the symmetry (dp/dx = 0) that the manifold with its point inlet does not: a real corner of size L
    assert np.max(error) < 0.025


def test_uniform_temperature_shift():
    law = Arrhenius(LAW, 5000.0, 230.0)
    design = CoatHanger(B, H, N)
    options = dict(preland_gap=H, lip=(0.025, 8e-4), nx=30, rows=(8, 0, 4))
    hot = FlatDie(law, 250.0, B, design.radius, design.land, **options).solve(Q)
    shifted = FlatDie(law, 230.0, B, design.radius, design.land, temperature=lambda x: 250.0 + 0 * x, **options).solve(Q)
    assert abs(shifted.inlet_pressure / hot.inlet_pressure - 1) < 1e-4
    assert np.max(np.abs(shifted.q / hot.q - 1)) < 1e-4
    # a colder edge takes less melt
    cold = FlatDie(law, 230.0, B, design.radius, design.land, temperature=lambda x: 230.0 - 10.0 * (x / B) ** 4, **options).solve(Q)
    assert cold.deviation[-3] < -0.03


def test_library_polypropylene_has_its_melt_flow_rate():
    mat = material.from_file('PP_homopolimero_MFR8_representativo')
    radius, length = 2.095e-3 / 2, 8e-3
    pressure = 2.16 * 9.80665 / (np.pi * (9.55e-3 / 2) ** 2)
    G = pressure / length
    mfr = float(TubeFluidity(mat.viscosity_law, 230.0)(radius, G)) * G * mat.rho * 1000 * 600
    assert 7.0 < mfr < 9.0
    assert 0.3 < local_index(mat.viscosity_law, 300.0, 230.0) < 0.5


def test_invalid_data():
    for bad in (dict(ratio=-1.0), dict(y_min=0.0)):
        try:
            CoatHanger(B, H, N, **bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    try:
        FlatDie(LAW, 230.0, B, lambda x: 0 * x + 5e-3, lambda x: 0 * x + 0.1, H, lip=(0.025, 8e-4),
                temperature=lambda x: 230.0 + 0 * x)
    except ValueError:
        pass
    else:
        raise AssertionError("temperature without a shift")


if __name__ == '__main__':
    tests = [v for k, v in dict(globals()).items() if k.startswith('test_') and callable(v)]
    for t in tests:
        t()
        print('ok', t.__name__)
    print(f"{len(tests)} pruebas superadas")
