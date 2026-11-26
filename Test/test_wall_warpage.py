"""Shrinkage and warpage of a blown part after the ejection (Source/Physics/WallWarpage.py, stage S6 of docs/PLAN_SOPLADO.md): the wall of an
axisymmetric membrane as a thin solid of hex27 with the contraction of every layer from its temperature at the ejection to room temperature.

Against exact solutions: a uniform temperature contracts the wall without stress (u = eps x); a temperature linear across the wall of a long
cylinder leaves, far from its ends, the bending fully restrained in both directions, sigma = E (eps_mean - eps(z)) / (1 - nu) (the classical
E alpha dT / (2 (1 - nu)) at the faces), and the mean radius contracts by the mean strain. Then the tube of Test/test_membrane.py, blown with the
heat through its wall and ejected after 4 s.

Run from the project root:  python -u Test/test_wall_warpage.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Physics.Membrane import AxisymmetricMembrane, MoldProfile, NeoHookean, ViscoelasticLaw, ViscoelasticMembrane, WallThermal, line_meridian
from Source.Physics.WallWarpage import WallWarpage

START = time.perf_counter()
E, NU = 1.0e9, 0.4
R0, H, L = 0.02, 1e-3, 0.1


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def tube():
    R, Z, conn = line_meridian((R0, 0.0), (R0, L), 20, 2)
    return AxisymmetricMembrane(R, Z, conn, H, NeoHookean(1e6))


def test_uniform_shrinkage_is_free():

    """The whole wall at 100 C cooled to 25 C with eps = -1e-4 (T - 25): every point moves by eps times its position (along z from the held
    node), to round-off, and there is no stress."""

    w = WallWarpage(tube(), 4, np.pi / 2, 2, E, NU)
    w.set_temperature(100.0)
    u = w.solve(lambda T: -1e-4 * (T - 25.0))
    e = -7.5e-3
    P = w.points()
    exact = np.column_stack([e * P[:, 0], e * P[:, 1], e * (P[:, 2] - P[w.anchor, 2])])
    used = np.unique(w.mesh.conn)
    err_u = np.max(np.abs(u[used] - exact[used])) / abs(e * R0)
    err_s = np.max(np.abs(w.stresses()[0][used])) / (E * abs(e))
    note(f"desplazamiento {err_u:.1e}, tensión {err_s:.1e}")
    assert err_u < 1e-8 and err_s < 1e-8


def test_gradient_across_a_long_cylinder():

    """A tube 100 mm long of radius 20 mm and wall 1 mm, the temperature falling linearly across the wall from about 100 C inside to 60 C
    outside (1000 cells), eps = -1e-4 (T - 25): in the middle of its length (far from the ends: the decay length of the bending is about
    4 mm) the hoop and axial stresses at the Gauss points are E (eps_mean - eps(z)) / (1 - nu) to 2 % (the thin-wall solution; the wall is
    h / R = 1/20 thick), and the mean radius changes by the mean strain to 2 %."""

    cells, alpha = 1000, 1e-4
    m = tube()
    w = WallWarpage(m, 4, np.pi / 2, 4, E, NU)
    T = np.linspace(100.0, 60.0, cells)
    w.set_temperature(np.repeat(T[None], m.n, axis=0))
    w.solve(lambda t: -alpha * (t - 25.0))
    S = w.solid.stress()
    xg = w.solid.disc.x_gp
    rg, zg, th = np.hypot(xg[..., 0], xg[..., 1]), xg[..., 2], np.arctan2(xg[..., 1], xg[..., 0])
    sel = np.abs(zg - L / 2) < 0.006
    centres = (np.arange(cells) + 0.5) / cells
    frac = (rg - (R0 - H / 2)) / H
    eps = -alpha * (np.interp(frac, centres, T) - 25.0)
    eps_mean = -alpha * (T.mean() - 25.0)
    exact = E / (1 - NU) * (eps_mean - eps)
    hoop = S[..., 0] * np.sin(th) ** 2 + S[..., 1] * np.cos(th) ** 2 - 2 * S[..., 3] * np.sin(th) * np.cos(th)
    ref = E * alpha * 40.0 / (2 * (1 - NU))
    err_h = np.max(np.abs(hoop[sel] - exact[sel])) / ref
    err_a = np.max(np.abs(S[..., 2][sel] - exact[sel])) / ref
    ur, _ = w.midsurface()
    err_r = abs(ur[len(ur) // 2] / R0 / eps_mean - 1)
    note(f"tensión de aro {err_h:.1e} y axial {err_a:.1e} de E alfa dT / (2 (1 - nu)) = {ref / 1e6:.2f} MPa; radio medio {err_r:.1e}")
    assert err_h < 2e-2 and err_a < 2e-2 and err_r < 2e-2


def test_blown_tube_ejected():

    """The tube held at both ends of Test/test_membrane.py, blown with the heat through its wall (10 layers, mold at 20 C) and ejected after
    4 s: the thin middle is near the mold temperature and the thicker parts by the clamps are hotter, so they contract more. The wall shrinks
    in radius between the contraction of its coldest and of its hottest layer, the part stays symmetric (the same on the two planes of
    symmetry), and the stresses are finite."""

    from Source.Physics.Rheology import arrhenius_shift
    Rt, Lt, Ht, Rm = 0.01, 0.1, 2e-3, 0.025
    R, Z, conn = line_meridian((Rt, 0.0), (Rt, Lt), 20, 2)
    m = ViscoelasticMembrane(R, Z, conn, Ht, ViscoelasticLaw([8e4, 2e4], [0.1, 1.0], 1e3, shift=arrhenius_shift(3000.0, 200.0)), layers=10)
    m.fix([0, len(R) - 1])
    th = WallThermal(m, 200.0, 950.0, 2200.0, 0.4, cells=10, h_inside=20.0, T_inside=25.0, h_outside=10.0, T_outside=25.0, h_contact=2000.0,
                     T_mold=20.0)
    m.blow(4.0, 2e-3, pressure=lambda t: 2e5 * min(t / 0.05, 1.0), mold=MoldProfile([(Rt, 0.0), (Rm, 0.0), (Rm, Lt), (Rt, Lt)]), thermal=th)
    shrink = lambda T: -1.5e-4 * (T - 25.0)
    w = WallWarpage(m, 4, np.pi / 2, 2, E, NU)
    w.set_temperature(th.T)
    u = w.solve(shrink)
    ur, uz = w.midsurface()
    rr = np.asarray(m.x)[:, 0]
    rel = ur / rr
    eps_lo, eps_hi = shrink(th.T.max()), shrink(th.T.min())
    P = w.points()
    a = (w.j == 0)
    b = (w.j == w.j.max())
    sym = np.max(np.abs(np.sort(u[a, 0]) - np.sort(u[b, 1]))) / np.max(np.abs(u))
    s, vm = w.stresses()
    note(f"contracción del radio de {-rel.max() * 100:.2f} a {-rel.min() * 100:.2f} % (las capas, de {-eps_hi * 100:.2f} a {-eps_lo * 100:.2f} %); "
         f"simetría {sym:.1e}; von Mises hasta {vm.max() / 1e6:.1f} MPa")
    assert np.all(rel <= eps_hi + 1e-12) and np.all(rel >= eps_lo - 1e-3) and sym < 1e-8 and np.all(np.isfinite(vm))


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
