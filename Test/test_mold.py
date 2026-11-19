"""The mold of the injection cycle (Source/Physics/Mold.py, HeleShawFilling.setMold / cool): conduction in a block with heat from the cavity at
an interface and convection on the other faces. Against exact or independent solutions: constant flux on a semi-infinite solid (hexahedra and
tetrahedra), the energy balance with convection (round-off), the melt at rest cooling on a mold block (a 1D finite-volume integration of
the coupled problem with solve_ivp, with contact conductance), and the energy of the cavity plus the mold kept at round-off.

Run from the project root:  python -u Test/test_mold.py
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
from Source.Physics.Rheology import Cross
from Source.enums import ElementType

START = time.perf_counter()
RHO_M, CP_M, K_M = 1000.0, 2000.0, 0.2                         # melt
RHO_S, CP_S, K_S = 7800.0, 460.0, 30.0                         # steel (rho cp = 3.59e6, alpha = 8.4e-6)


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def column(nz, depth, element_type=ElementType.hexahedron, lateral=1e-3, nxy=1):

    """A block lateral x lateral x depth with its top face (z = depth) as the interface: a 1D column. Returns the mesh and the interface faces."""

    mesh = Mesh()
    mesh.generate3DMesh((lateral, lateral, depth), (nxy, nxy, nz), element_type)
    top = mesh.boundary_faces(lambda x, y, z: z > depth * (1 - 1e-9))
    return mesh, top


def test_semi_infinite_flux():

    """Constant flux q on the face of a deep block (1 mm lateral cell, 40 mm deep, 0.25 mm elements): the surface temperature rise follows
    2 q sqrt(alpha t / pi) / k (to 2 % at t = 0.3 and 1 s, backward Euler with dt = 2 ms) with hexahedra and with tetrahedra."""

    q, T0 = 1e5, 50.0
    alpha = K_S / (RHO_S * CP_S)
    out = []
    for element_type in (ElementType.hexahedron, ElementType.tetrahedron):
        mesh, top = column(160, 0.04, element_type)
        mold = Mold(mesh, RHO_S, CP_S, K_S, T0=T0).setInterface(top)
        worst = 0.0
        for k in range(1, 501):
            Ts = mold.step(0.002, q * mold.interface_area)
            t = 0.002 * k
            if k in (150, 500):
                exact = 2.0 * q * np.sqrt(alpha * t / np.pi) / K_S
                worst = max(worst, abs((Ts.mean() - T0) / exact - 1.0))
        out.append(worst)
    note(f"surface temperature rise against 2 q sqrt(alpha t / pi) / k: hexahedra {out[0]:.1e}, tetrahedra {out[1]:.1e}")
    assert max(out) < 2e-2


def test_energy_balance():

    """A block with the interface heated unevenly, convection (h = 300, T_ext = 20 C) on the opposite face and on the sides, steps of different
    size (cg and direct): the change of the heat content equals what the interface gave minus what the convection took away, to 1e-12."""

    out = []
    for direct in (False, True):
        mesh = Mesh()
        mesh.generate3DMesh((0.02, 0.01, 0.03), (4, 2, 6), ElementType.hexahedron)
        top = mesh.boundary_faces(lambda x, y, z: z > 0.03 * (1 - 1e-9))
        bottom = mesh.boundary_faces(lambda x, y, z: z < 1e-9)
        sides = mesh.boundary_faces(lambda x, y, z: (x < 1e-9) | (x > 0.02 * (1 - 1e-9)))
        mold = Mold(mesh, RHO_S, CP_S, K_S, T0=60.0).addConvection(bottom, 300.0, 20.0).addConvection(sides, 80.0, 20.0).setInterface(top)
        mold.direct = direct
        e0 = mold.energy()
        rng = np.random.default_rng(2)
        Q = rng.uniform(5.0, 50.0, len(mold.interface_nodes))
        for dt in (1e-3, 0.01, 0.1, 0.1, 1.0, 1.0):
            mold.step(dt, Q if dt < 1.0 else 0.2 * Q)
        gap = abs((mold.energy() - e0) - (mold.heat_in - mold.heat_out)) / mold.heat_in
        out.append((gap, mold.heat_in, mold.heat_out))
    note(f"balance: cg {out[0][0]:.1e}, direct {out[1][0]:.1e} (given {out[0][1]:.1f} J, taken away {out[0][2]:.1f} J)")
    assert all(o[0] < 1e-12 and o[2] > 0 for o in out)


def coupled_reference(b, htc, T_melt, T0, depth, t_end, times, n_melt=200, n_mold=400):

    """The melt (half gap b, adiabatic at the centre) and the mold (depth, adiabatic at the far end) with the contact conductance htc, by finite
    volumes: the temperature of the last cell of the melt, of the surface of the mold and of the centre at `times` (solve_ivp BDF)."""

    dx = b / n_melt
    Cm = RHO_M * CP_M * dx * np.ones(n_melt)
    gm = K_M / dx
    z = depth * np.linspace(0, 1, n_mold + 1) ** 1.5                          # nodes graded towards the interface at z = 0
    Cs = np.zeros(n_mold + 1)
    dz = np.diff(z)
    Cs[:-1] += 0.5 * RHO_S * CP_S * dz
    Cs[1:] += 0.5 * RHO_S * CP_S * dz
    gs = K_S / dz
    g_c = 1.0 / (0.5 * dx / K_M + 1.0 / htc)
    N = n_melt + n_mold + 1
    C = np.concatenate([Cm, Cs])

    def rhs(_, T):
        Tm, Ts = T[:n_melt], T[n_melt:]
        dT = np.zeros(N)
        f = gm * (Tm[1:] - Tm[:-1])
        dT[:n_melt - 1] += f
        dT[1:n_melt] -= f
        c = g_c * (Tm[-1] - Ts[0])
        dT[n_melt - 1] -= c
        dT[n_melt] += c
        fs = gs * (Ts[1:] - Ts[:-1])
        dT[n_melt:-1] += fs
        dT[n_melt + 1:] -= fs
        return dT / C

    sol = solve_ivp(rhs, (0.0, t_end), np.concatenate([np.full(n_melt, T_melt), np.full(n_mold + 1, T0)]), method='BDF', t_eval=times, rtol=1e-8,
                    atol=1e-8)
    return sol.y[n_melt - 1], sol.y[n_melt], sol.y[0]


def plate(nxy=2):
    mesh = Mesh()
    mesh.generate2DMesh((0.004, 0.004), (nxy, nxy), ElementType.quadrilateral)
    law = Cross(4565.0, 1.778e4, 0.2619)
    fill = HeleShawFilling(mesh, 2e-3, law, T=230.0)
    x = np.linspace(0.0, 1.0, 25)
    fill.setThermal(230.0, 50.0, RHO_M, CP_M, K_M, htc=3000.0, T_noflow=None, cells=24, edges=1.0 - (1.0 - x) ** 2, viscous_heating=False)
    fill.fill_factor[:] = 1.0
    return mesh, fill


def test_cavity_on_a_mold():

    """The filled gap (2 mm, melt at 230 C) at rest on a steel block (50 C, 40 mm deep, 0.25 mm elements, matching nodes) with a contact
    conductance of 3000 W/m2K, cooling for 3 s in steps of 10 ms: the temperature of the wall cell of the melt, of the surface of the mold and of the
    centre against the 1D finite-volume integration of the coupled problem (graded, solve_ivp), within 1.5 % of the temperature difference."""

    mesh, fill = plate()
    mold_mesh = Mesh()
    mold_mesh.generate3DMesh((0.004, 0.004, 0.04), (2, 2, 160), ElementType.hexahedron, origin=(0.0, 0.0, -0.04))
    top = mold_mesh.boundary_faces(lambda x, y, z: z > -1e-9)
    mold = Mold(mold_mesh, RHO_S, CP_S, K_S, T0=50.0).setInterface(top)
    fill.setMold(mold)
    times = np.array([0.5, 1.0, 2.0, 3.0])
    ref_wall, ref_surface, ref_centre = coupled_reference(1e-3, 3000.0, 230.0, 50.0, 0.04, 3.0, times)
    got = []
    t = 0.0
    for target in times:
        fill.cool(target - t, 0.01)
        t = target
        i = int(np.argmin(np.linalg.norm(fill.xy - np.array([0.002, 0.002]), axis=1)))
        got.append((fill.T[i, -1], mold.T[mold.interface_nodes][fill.mold['map'][i]], fill.T[i, 0]))
    got = np.array(got)
    errors = np.array([np.abs(got[:, 0] - ref_wall), np.abs(got[:, 1] - ref_surface), np.abs(got[:, 2] - ref_centre)]) / 180.0
    note(f"wall cell {got[-1, 0]:.2f} against {ref_wall[-1]:.2f} C, mold surface {got[-1, 1]:.2f} against {ref_surface[-1]:.2f} C, centre {got[-1, 2]:.2f} "
         f"against {ref_centre[-1]:.2f} C; the largest difference {errors.max():.1e} of the step")
    assert errors.max() < 1.5e-2


def test_energy_of_cavity_and_mold():

    """The cavity at rest on the block with convection at the far end of the mold: the heat that the melt loses equals the heat that the mold
    gains plus what the convection takes away, to 1e-11 of it (the coupling is conservative step by step, also with a partly filled cavity)."""

    mesh, fill = plate(nxy=3)
    fill.fill_factor[:] = np.where(fill.xy[:, 0] < 0.003, 1.0, 0.4)                          # a partly filled cavity
    mold_mesh = Mesh()
    mold_mesh.generate3DMesh((0.004, 0.004, 0.03), (3, 3, 60), ElementType.hexahedron, origin=(0.0, 0.0, -0.03))
    top = mold_mesh.boundary_faces(lambda x, y, z: z > -1e-9)
    bottom = mold_mesh.boundary_faces(lambda x, y, z: z < -0.03 + 1e-9)
    mold = Mold(mold_mesh, RHO_S, CP_S, K_S, T0=50.0).addConvection(bottom, 500.0, 25.0).setInterface(top)
    fill.setMold(mold)
    e_cavity, e_mold = fill.cavity_energy(), mold.energy()
    fill.cool(2.0, 0.02)
    lost = e_cavity - fill.cavity_energy()
    gained = mold.energy() - e_mold
    gap = abs(lost - (gained + mold.heat_out)) / lost
    note(f"the melt lost {lost:.3f} J; the mold gained {gained:.3f} J and the convection took away {mold.heat_out:.3f} J; the difference {gap:.1e} of the loss")
    assert gap < 1e-11 and lost > 0 and mold.heat_out > 0


def test_filling_on_a_mold():

    """A plate 60 x 20 x 2 mm filled in 1 s (Cross-WLF melt at 230 C, T_noflow 120 C, htc 5000) on a steel block at 50 C (20 mm deep, 24 x 8 x 20
    elements matching the cavity nodes) against the same filling with the wall held at 50 C: the mold warms at the surface a few degrees, so the
    peak pressure is lower by a few per cent (0.3 to 5 %), and the surface of the mold stays between 50 C and the melt temperature."""

    out = {}
    for with_mold in (False, True):
        mesh = Mesh()
        mesh.generate2DMesh((0.06, 0.02), (24, 8), ElementType.quadrilateral)
        law = Cross(4565.0, 1.778e4, 0.2619)
        fill = HeleShawFilling(mesh, 2e-3, law, T=230.0)
        fill.setThermal(230.0, 50.0, RHO_M, CP_M, K_M, htc=5000.0, T_noflow=120.0, cells=12)
        fill.addGate(mesh.boundary_edges(lambda x, y: x < 1e-9 and abs(y - 0.01) < 0.0051), float(np.sum(fill.volume)) / 1.0)
        mold = None
        if with_mold:
            mm = Mesh()
            mm.generate3DMesh((0.06, 0.02, 0.02), (24, 8, 20), ElementType.hexahedron, origin=(0.0, 0.0, -0.02))
            mold = Mold(mm, RHO_S, CP_S, K_S, T0=50.0).setInterface(mm.boundary_faces(lambda x, y, z: z > -1e-9))
            fill.setMold(mold)
            e0, m0 = fill.cavity_energy(), mold.energy()
        h = np.array(fill.fill(progress=False, batch=0.1))
        out[with_mold] = (h[:, 2].max(), fill, mold)
    p0, p1 = out[False][0], out[True][0]
    fill, mold = out[True][1], out[True][2]
    surface = mold.interface_temperature()
    note(f"peak pressure {p0 / 1e6:.3f} MPa with the wall at 50 C, {p1 / 1e6:.3f} MPa on the mold ({100 * (p1 / p0 - 1):+.2f} %); mold surface {surface.min():.1f} to "
         f"{surface.max():.1f} C")
    assert 0.003 < (p0 - p1) / p0 < 0.05 and surface.min() >= 50.0 - 1e-9 and surface.max() < 200.0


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
