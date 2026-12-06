"""Plasticating single-screw extruder in 1D (Source/Physics/Plasticating.py): the hopper pressure (Janssen), the solids plug (Darnell-Mol) against
an independent force balance, the solid bed profiles of the melting zone (Tadmor) against their closed forms, the melt film against a numerical
integration, the melt channel against the 3D developed channel (ScrewChannel), and the operating point with its flags.

Run from the project root:  python Test/test_plasticating.py
"""

import logging
import os
import sys
import traceback

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Physics.Plasticating import Polymer, Screw, PlasticatingExtruder, janssen_pressure
from Source.Physics.Extruder import ScrewChannel, tadmor_shape_factors

ex_shape = lambda W, H: tadmor_shape_factors(W, H)[1]
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)

D = 60e-3
MU = 800.0


def _polymer(**changes):
    options = dict(rho_bulk=520.0, rho_bed=750.0, rho_m=740.0, f_barrel=0.45, f_screw=0.25, T_m=165.0, heat_of_fusion=100e3, C_s=2100.0,
                   k_m=0.18, Cp_m=2800.0, mu=MU, T_feed=25.0)
    options.update(changes)
    return Polymer(**options)


def test_janssen_limits():

    """A shallow column weighs rho g h; a deep one saturates at rho g D / (4 f K)."""

    shallow = janssen_pressure(520.0, 1e-3, 0.3, 0.3, 0.4)
    deep = janssen_pressure(520.0, 50.0, 0.3, 0.3, 0.4)
    assert abs(shallow / (520.0 * 9.81 * 1e-3) - 1.0) < 3e-3, shallow
    assert abs(deep / (520.0 * 9.81 * 0.3 / (4 * 0.3 * 0.4)) - 1.0) < 1e-12, deep


def test_plug_kinematics_and_force_balance():

    """The conveying angle that carries a mass flow gives it back through the velocity of the plug, the angle of the barrel relative to the plug
    is theta, and dP/dz = B P balances the forces on a slice of the plug written as vectors (barrel friction along the relative velocity,
    root, flanks and the reaction of the pushing flight against the motion, pressure)."""

    screw = Screw(D, D, 6e-3, [(0.3, 8e-3, 8e-3)])
    m = _polymer(K=0.7)
    ex = PlasticatingExtruder(screw, m, 30.0)
    rpm, H, phi, W = 90.0, 8e-3, screw.phi, screw.W
    V_b = np.pi * D * rpm / 60.0
    for fraction in (0.05, 0.3, 0.7):
        G = fraction * ex.plug_capacity(rpm, H)
        theta = ex.conveying_angle(G, rpm, H)
        V_pl = V_b * np.sin(theta) / np.sin(theta + phi)
        t = np.array([np.cos(phi), np.sin(phi)]); n = np.array([-np.sin(phi), np.cos(phi)])   # (circumferential, axial)
        G_back = m.rho_bed * V_pl * np.sin(phi) * np.pi * H * (D - H) * W / (W + screw.e)
        relative = V_b * np.array([1.0, 0.0]) - V_pl * t
        assert abs(G_back / G - 1.0) < 1e-12
        assert abs(np.arctan2(-relative[1], relative[0]) - theta) < 1e-12
        P, dz = 1e5, 1.0                                        # per unit length of channel
        barrel = m.f_b * P * W * relative / np.linalg.norm(relative)
        reaction = -np.dot(barrel, n)                           # the flight holds the plug in the channel
        brake = -(m.f_s * P * W + 2.0 * m.f_s * m.K * P * H + m.f_s * reaction) * t
        pressure = -ex.plug_growth(theta, H) * P * W * H * t
        total = barrel + brake + pressure + reaction * n
        assert np.linalg.norm(total) < 1e-9 * m.f_b * P * W, total


def test_solids_pressure_is_exponential():

    """A cold barrel (no melting) and a constant depth: the plug pressure is P0 exp(B z), z = a / sin(phi), the unmelted flag is set."""

    screw = Screw(D, D, 6e-3, [(0.4, 8e-3, 8e-3)])
    ex = PlasticatingExtruder(screw, _polymer(), 30.0, hopper_pressure=3e3, n=400)
    G = 0.2 * ex.plug_capacity(60.0, 8e-3)
    r = ex.run(60.0, G)
    B = ex.plug_growth(ex.conveying_angle(G, 60.0, 8e-3), 8e-3)
    exact = 3e3 * np.exp(B * r['a'] / np.sin(screw.phi))
    assert np.abs(r['P'] / exact - 1.0).max() < 1e-10 and r['unmelted'] and r['melt_start'] is None


def _melting(sections, G, rpm=60.0, n=3000):
    screw = Screw(D, D, 6e-3, sections)
    ex = PlasticatingExtruder(screw, _polymer(), 220.0, n=n)
    r = ex.run(rpm, G)
    V_b = np.pi * D * rpm / 60.0
    V_sz = G / (ex.polymer.rho_bed * screw.W * sections[0][1])
    V_j = np.sqrt(V_b ** 2 - 2 * V_b * V_sz * np.cos(screw.phi) + V_sz ** 2)
    Phi = ex.melting_constant(220.0, V_j, screw.W, rpm)[0]
    return screw, ex, r, Phi, V_sz


def test_solid_bed_in_a_channel_of_constant_depth():

    """Newtonian melt, constant depth: X / W = (1 - Phi z / (2 rho_s V_sz H sqrt(W)))^2 and the bed is gone at z = 2 rho_s V_sz H sqrt(W) / Phi."""

    H = 4e-3
    screw, ex, r, Phi, V_sz = _melting([(1.2, H, H)], G=30.0 / 3600.0)
    z = r['a'] / np.sin(screw.phi)
    end = 2 * ex.polymer.rho_bed * V_sz * H * np.sqrt(screw.W) / Phi
    exact = np.clip(1.0 - z / end, 0.0, None) ** 2
    print(f"    melting length {end * np.sin(screw.phi) / D:.2f} D (march {r['melt_end'] / D:.2f} D); "
          f"bed error {np.abs(r['X_W'] - exact).max():.1e}")
    assert np.abs(r['X_W'] - exact).max() < 1e-6
    assert abs(r['melt_end'] / (end * np.sin(screw.phi)) - 1.0) < 1e-6 and not r['unmelted']


def test_solid_bed_in_a_tapered_channel():

    """Linear taper H = H1 - A z: X / W = [psi/A - (psi/A - 1) sqrt(H1 / H)]^2, psi = Phi / (rho_s V_sz sqrt(W)) (Tadmor)."""

    H1, H2, L = 8e-3, 3e-3, 0.6
    screw, ex, r, Phi, V_sz = _melting([(L, H1, H2)], G=40.0 / 3600.0)
    A = (H1 - H2) / (L / np.sin(screw.phi))
    psi = Phi / (ex.polymer.rho_bed * V_sz * np.sqrt(screw.W))
    exact = np.clip(psi / A - (psi / A - 1.0) * np.sqrt(H1 / r['H']), 0.0, None) ** 2
    melting = r['zone'] == 1
    print(f"    psi/A = {psi / A:.3f}; bed gone at {r['melt_end'] / D:.2f} D; error {np.abs(r['X_W'] - exact)[melting].max():.1e}")
    assert np.abs(r['X_W'] - exact)[melting].max() < 1e-5 and r['melt_end'] is not None


def test_melt_film_against_a_numerical_integration():

    """The melting rate Phi sqrt(X) is the drag flow out of the film, rho_m V_bx delta(X) / 2, with delta from the heat balance at the interface
    and the mass balance of the film integrated across the bed (solve_ivp), with dissipation in the film."""

    screw = Screw(D, D, 6e-3, [(0.5, 6e-3, 6e-3)])
    m = _polymer()
    ex = PlasticatingExtruder(screw, m, 230.0)
    rpm, X, V_j = 90.0, 0.8 * screw.W, 0.25
    Phi, delta, mu = ex.melting_constant(230.0, V_j, X, rpm)
    V_bx = np.pi * D * rpm / 60.0 * np.sin(screw.phi)
    A = (m.k_m * (230.0 - m.T_m) + 0.5 * mu * V_j ** 2) / (m.C_s * (m.T_m - m.T_feed) + m.lam)
    # film: flux F(x) = rho V_bx delta / 2 grows by the melting w = A / delta
    sol = solve_ivp(lambda x, F: [A * m.rho_m * V_bx / (2.0 * F[0])], (1e-12, X), [np.sqrt(A * m.rho_m * V_bx * 1e-12)], rtol=1e-11, atol=1e-16)
    F = sol.y[0, -1]
    print(f"    Phi sqrt(X) = {Phi * np.sqrt(X):.5e}, film integration {F:.5e} kg/(m s); delta {delta * 1e6:.1f} um "
          f"(integration {2 * F / (m.rho_m * V_bx) * 1e6:.1f})")
    assert abs(Phi * np.sqrt(X) / F - 1.0) < 1e-6 and abs(delta / (2 * F / (m.rho_m * V_bx)) - 1.0) < 1e-6


def test_melt_channel_against_the_3d_developed_channel():

    """The 1D melt channel (Tadmor's shape factors) against ScrewChannel (3D, no clearance) at the same flow: the pressure gradient that carries
    it is the one the 3D channel needs, within the mesh error of the 3D channel (measured on the drag flow: here the pressure flow takes most of
    it back, and the net flow is a small difference)."""

    H = 4e-3
    screw = Screw(D, D, 6e-3, [(0.5, H, H)])
    ex = PlasticatingExtruder(screw, _polymer(), 230.0)
    rpm = 60.0
    Q = 4e-6
    dPdz, _ = ex.melt_gradient(Q, screw.W, H, rpm, 230.0)
    channel = ScrewChannel(D, H, D, 6e-3, mu=MU, nx=24, ny=8)
    r = channel.solve(rpm, dPdz / np.sin(screw.phi))
    drag = ex.melt_gradient(0.0, screw.W, H, rpm, 230.0)[0] * screw.W * H ** 3 * ex_shape(screw.W, H) / (12.0 * MU)
    print(f"    1D: dP/dz {dPdz / 1e6:.3f} MPa/m for Q = {Q * 1e6:.3f} cm3/s; 3D at that gradient Q = {r['Q'] * 1e6:.4f} cm3/s "
          f"(difference {abs(r['Q'] - Q) / drag:.1e} of the drag flow {drag * 1e6:.2f} cm3/s)")
    assert abs(r["Q"] - Q) < 3e-3 * drag, (r["Q"], Q)       # the 3D mesh of 24 x 8 is 1.6e-3 off Tadmor at no gradient


def _extruder(die_scale=1.0, **changes):
    screw = Screw(D, D, 6e-3, [(10 * D, 8e-3, 8e-3), (10 * D, 8e-3, 3e-3), (10 * D, 3e-3, 3e-3)])
    barrel = [(4 * D, 50.0), (30 * D, 220.0)]
    die = lambda Q: die_scale * 1.5e7 * (Q / 1.5e-5) ** 0.5
    return PlasticatingExtruder(screw, _polymer(**changes), barrel, die=die, hopper_pressure=janssen_pressure(520.0, 0.5, 0.25), n=800)


def test_operating_point_and_flags():

    """Flood feeding: the pressure at the tip is what the die asks for the throughput; a more restrictive die lowers it. Flags: a throughput
    beyond the capacity of the plug is refused, a short hot zone leaves pellets unmelted, and a steep compression fed hard jams the bed."""

    ex = _extruder()
    r = ex.run(90.0)
    tight = _extruder(die_scale=2.0).run(90.0)
    print(f"    {r['G'] * 3600:.1f} kg/h at {r['P_end'] / 1e5:.0f} bar (die x2: {tight['G'] * 3600:.1f} kg/h at {tight['P_end'] / 1e5:.0f} bar); "
          f"melting {r['melt_start'] / D:.1f} -> {r['melt_end'] / D:.1f} D; {r['power'] / 1e3:.2f} kW, {r['specific_energy'] / 3.6e6:.3f} kWh/kg")
    assert abs(r['P_end'] / ex.die(r['Q']) - 1.0) < 1e-6 and tight['G'] < r['G'] and tight['P_end'] > r['P_end']
    assert not (r['unmelted'] or r['plugging'] or r['solids_limited'])
    assert abs(r['torque'] * 2 * np.pi * 90.0 / 60.0 / r['power'] - 1.0) < 1e-12 and r['power'] > 0.0
    try:
        ex.run(90.0, G=1.01 * ex.plug_capacity(90.0, 8e-3))
        raise AssertionError("a throughput beyond the capacity of the plug was accepted")
    except ValueError:
        pass
    cold = PlasticatingExtruder(ex.screw, ex.polymer, [(26 * D, 50.0), (30 * D, 220.0)], n=800).run(90.0, G=r['G'])
    assert cold['unmelted'] and cold['melt_start'] is not None
    steep = Screw(D, D, 6e-3, [(4 * D, 10e-3, 10e-3), (2 * D, 10e-3, 2.5e-3), (10 * D, 2.5e-3, 2.5e-3)])
    jam = PlasticatingExtruder(steep, ex.polymer, [(2 * D, 50.0), (30 * D, 220.0)], n=800).run(120.0, G=0.5 * ex.plug_capacity(120.0, 10e-3))
    assert jam['plugging'], jam['X_W'].max()


TESTS = [
    test_janssen_limits,
    test_plug_kinematics_and_force_balance,
    test_solids_pressure_is_exponential,
    test_solid_bed_in_a_channel_of_constant_depth,
    test_solid_bed_in_a_tapered_channel,
    test_melt_film_against_a_numerical_integration,
    test_melt_channel_against_the_3d_developed_channel,
    test_operating_point_and_flags,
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
