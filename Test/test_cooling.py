"""Cooling channels of the mold (Source/Physics/Cooling.py, Mold.addChannel, Source/Pre_processing/MoldMesh.py): the correlations of the pipe, the
coolant marched along a channel (exact for a wall at constant temperature: against the whole-length exponential and an integration with
solve_ivp, whatever the number of stations), the block with its holes meshed by gmsh (groups, areas, volume), the steady block (the coolant
takes what the interface gives, to the tolerance of the coupling) and the cycles of a cavity on a mold with a channel.

Run from the project root:  python -u Test/test_cooling.py
"""

import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Pre_processing.MoldMesh import block_with_channels
from Source.Physics.Cooling import Channel, Coolant, nusselt_dittus_boelter, nusselt_gnielinski, prandtl, reynolds
from Source.Physics.HeleShaw import HeleShawFilling
from Source.Physics.Mold import Mold
from Source.Physics.Cycle import MoldCycle
from Source.Physics.Rheology import Cross
from Source.enums import ElementType

START = time.perf_counter()
RHO_S, CP_S, K_S = 7800.0, 460.0, 30.0
LX, LY, LZ = 0.02, 0.02, 0.015
D_CH, Z_CH = 4e-3, -0.008


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def test_correlations():

    """Gnielinski at Re = 1e4, Pr = 7 (the formula written out: 79.5), laminar 3.66, continuous across the transition and increasing with Re; Dittus-
    Boelter 0.023 Re^0.8 Pr^0.4; Re and Pr of water in a pipe of 4 mm (0.03 kg/s: Re = 10 730, Pr = 6.1) and the h that follow."""

    Re, Pr = 1e4, 7.0
    f = (0.79 * np.log(Re) - 1.64) ** -2
    hand = (f / 8) * (Re - 1000) * Pr / (1 + 12.7 * np.sqrt(f / 8) * (Pr ** (2 / 3) - 1))
    e_g = abs(nusselt_gnielinski(Re, Pr) / hand - 1.0)
    e_db = abs(nusselt_dittus_boelter(Re, Pr) / (0.023 * Re ** 0.8 * Pr ** 0.4) - 1.0)
    grid = np.linspace(500.0, 30000.0, 600)
    nu = np.array([nusselt_gnielinski(r, Pr) for r in grid])
    jump = np.max(np.abs(np.diff(nu)))
    water = Coolant()
    ch = Channel(np.array([[0, 0, 0], [0.1, 0, 0]]), D_CH, 0.03, 25.0)
    note(f"Gnielinski {nusselt_gnielinski(Re, Pr):.2f} (hand {hand:.2f}); laminar {nusselt_gnielinski(1000.0, Pr):.2f}; largest step of Nu on a grid of 50 in Re {jump:.2f}; "
         f"water, 4 mm, 0.03 kg/s: Re {ch.Re:.0f}, Pr {ch.Pr:.2f}, Nu {ch.Nu:.1f}, h {ch.h:.0f} W/m2K")
    assert e_g < 1e-14 and e_db < 1e-14 and nusselt_gnielinski(1000.0, Pr) == 3.66 and np.all(np.diff(nu) >= -1e-9) and jump < 3.0 and 77 < hand < 82
    assert abs(ch.Re - reynolds(0.03, D_CH, water)) < 1e-9 and abs(ch.Pr - prandtl(water)) < 1e-12


def test_coolant_marching():

    """The coolant along a channel of 0.5 m with the wall at 80 C and the water entering at 25 C (0.02 kg/s, 8 mm): the outlet temperature is
    T_w - (T_w - T_in) exp(-h pi d L / (m cp)) for 1, 7 and 100 stations (1e-12), and agrees with the integration of dT/ds = h pi d (T_w - T) / (m cp)
    by solve_ivp (1e-9); the heat of the stretches adds up to m cp (T_out - T_in)."""

    pts = np.array([[0, 0, 0], [0.5, 0, 0]])
    out = []
    for n in (1, 7, 100):
        ch = Channel(pts, 8e-3, 0.02, 25.0, station_length=0.5 / n)
        ch.set_stations(n, np.full(n, ch.h * np.pi * ch.d * 0.5 / n), np.full(n, 1e-4))
        ch.march(np.full(n, 80.0))
        out.append((ch.outlet_temperature(), ch))
    C = out[0][1].m_dot * out[0][1].coolant.cp
    exact = 80.0 - 55.0 * np.exp(-out[0][1].h * np.pi * 8e-3 * 0.5 / C)
    ref = solve_ivp(lambda s, T: out[0][1].h * np.pi * 8e-3 * (80.0 - T) / C, (0.0, 0.5), [25.0], rtol=1e-12, atol=1e-12).y[0, -1]
    e_exact = max(abs(o[0] - exact) for o in out)
    e_ivp = abs(out[0][0] - ref)
    e_heat = max(abs(np.sum(o[1].q) - C * (o[0] - 25.0)) / abs(C * (o[0] - 25.0)) for o in out)
    note(f"outlet {out[0][0]:.4f} C (exact {exact:.4f}); differences {e_exact:.1e}, against solve_ivp {e_ivp:.1e}; heat {e_heat:.1e}")
    assert e_exact < 1e-12 and e_ivp < 1e-9 and e_heat < 1e-12


def make_block(element_size=2.5e-3):
    return block_with_channels((LX, LY, LZ), [((-1e-3, LY / 2, Z_CH), (LX + 1e-3, LY / 2, Z_CH), D_CH)], element_size)


def test_block_mesh():

    """The block 20 x 20 x 15 mm with a hole of 4 mm along x, meshed by gmsh: the groups cavity (area = 400 mm2 to 1e-9), channel_0 and outer; the
    area of the hole against pi d L (a polygon of 12 or more elements: 0.97 to 1.00); the volume against the box minus the cylinder (to 2 %)."""

    from Source.Simulation.Discretization import Discretization
    mesh = make_block()
    disc = Discretization(mesh)
    volume = float(disc.detJw.sum())
    cavity = disc.facets(mesh.boundary_faces('cavity')).detJw.sum()
    hole = disc.facets(mesh.boundary_faces('channel_0')).detJw.sum()
    expected = LX * LY * LZ - np.pi * (D_CH / 2) ** 2 * LX
    note(f"{mesh.getNoN()} nodes, {mesh.getNoE()} tetrahedra; groups {sorted(mesh.groups)}; cavity {cavity * 1e6:.4f} mm2, hole {hole / (np.pi * D_CH * LX):.4f} of pi d L, "
         f"volume {volume / expected:.4f} of the exact")
    assert {'cavity', 'channel_0', 'outer'} <= set(mesh.groups) and abs(cavity / (LX * LY) - 1.0) < 1e-9
    assert 0.97 < hole / (np.pi * D_CH * LX) < 1.0 and abs(volume / expected - 1.0) < 0.02


def block_mold(flow, T_in=25.0, T0=25.0):
    mesh = make_block()
    mold = Mold(mesh, RHO_S, CP_S, K_S, T0=T0).setInterface(mesh.boundary_faces('cavity'))
    channel = Channel(np.array([[0.0, LY / 2, Z_CH], [LX, LY / 2, Z_CH]]), D_CH, flow, T_in, station_length=4e-3)
    mold.addChannel(channel, mesh.boundary_faces('channel_0'))
    return mesh, mold, channel


def test_steady_block():

    """The block with the interface heated at 100 W (uniform) and the water at 0.03 kg/s entering at 25 C, run to the steady state with steps of
    100 s (direct solver): the coolant takes the heat (m cp (T_out - T_in) = 100 W to 1e-4), what the mold counts as taken by the convection is the
    heat of the coolant (1e-6) and the coolant warms along the channel; with twice the flow the coolant warms half as much and the mold is cooler."""

    out = []
    for flow in (0.03, 0.06):
        mesh, mold, channel = block_mold(flow)
        mold.direct = True
        Q = 100.0 * mold.interface_area / mold.interface_area.sum()
        for _ in range(40):
            mold.step(100.0, Q)
        steady = channel.m_dot * channel.coolant.cp * (channel.outlet_temperature() - channel.T_in)
        s, T = channel.profile()
        out.append((steady, channel, mold, np.all(np.diff(T) > 0), mold.heat_out / mold.heat_in - 1.0, channel.heat / mold.heat_out - 1.0))
    (p1, c1, m1, mono1, b1, k1), (p2, c2, m2, mono2, b2, k2) = out
    note(f"coolant heat {p1:.4f} W against 100 W; outlet {c1.outlet_temperature():.3f} C (inlet 25); with twice the flow {c2.outlet_temperature() - 25:.3f} against "
         f"{(c1.outlet_temperature() - 25) / 2:.3f} K; mold surface {m1.interface_temperature().mean():.2f} against {m2.interface_temperature().mean():.2f} C; "
         f"heat_out / heat_in - 1: {b1:.1e}; coolant heat against mold heat_out {k1:.1e}")
    assert abs(p1 / 100.0 - 1.0) < 1e-4 and abs(p2 / 100.0 - 1.0) < 1e-4 and mono1 and mono2 and abs(k1) < 1e-6
    assert abs((c2.outlet_temperature() - 25) / ((c1.outlet_temperature() - 25) / 2) - 1.0) < 1e-3
    assert m2.interface_temperature().mean() < m1.interface_temperature().mean()


def prefilled_cavity():
    mesh = Mesh()
    mesh.generate2DMesh((LX, LY), (10, 10), ElementType.quadrilateral)
    fill = HeleShawFilling(mesh, 2e-3, Cross(4565.0, 1.778e4, 0.2619), T=230.0)
    x = np.linspace(0.0, 1.0, 25)
    fill.setThermal(230.0, 40.0, 1000.0, 2000.0, 0.2, htc=3000.0, T_noflow=None, cells=24, edges=1.0 - (1.0 - x) ** 2, viscous_heating=False)
    fill.fill_factor[:] = 1.0
    return fill


def test_cycles_with_a_channel():

    """Cycles of a cavity (20 x 20 x 2 mm, melt at 230 C, ejected at a core temperature of 110 C, the mold open for 3 s) on the block with the channel
    (water at 25 C, 0.03 kg/s) until the mold stops changing (0.01 C): converged, every cycle balances its energy (1e-9), the heat that the coolant
    took is what the mold counted as taken by the convection (1e-6), the coolant leaves warmer than it enters, and at the periodic state the
    heat of the melt is given away between the coolant and the air (the energy of the mold changes by under 1 % of it)."""

    mesh, mold, channel = block_mold(0.03, T0=25.0)
    cycle = MoldCycle(prefilled_cavity, mold, 110.0, t_open=3.0, dt_cool=0.05, dt_open=0.25)
    history = cycle.run(max_cycles=60, tol=0.01)
    last = history[-1]
    note(f"{len(history)} cycles, converged: {cycle.converged}; cooling {last['t_cool']:.3f} s; surface at the start {last['surface_start_mean']:.2f} C; "
         f"outlet {channel.outlet_temperature():.3f} C; energy change of the last cycle {abs(last['energy_change']) / last['heat_in']:.1e} of the heat in; "
         f"coolant heat against heat_out {channel.heat / mold.heat_out - 1.0:.1e}; balance {max(r['balance'] for r in history):.1e}")
    assert cycle.converged and max(r['balance'] for r in history) < 1e-9 and abs(channel.heat / mold.heat_out - 1.0) < 1e-6
    assert channel.outlet_temperature() > channel.T_in and abs(last['energy_change']) / last['heat_in'] < 1e-2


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
