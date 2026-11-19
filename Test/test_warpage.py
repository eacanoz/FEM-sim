"""Warpage of a plate from the temperature across its thickness (Source/Physics/Warpage.py): the cooling of the column with its two faces at different
temperatures against the series of the slab, the isotropic contraction of the PVT law, the curvature of the plate as a 3D solid (hex27, one layer
of elements per cell of the column) against the formula k = integral eps z dz / integral z^2 dz, the symmetry (a column symmetric in z does not bend
and the mirrored one bends the other way), and the whole chain: melt cooled in a mold with its halves at 40 and 80 C, ejected at a core temperature
of 130 C, cooled to room temperature.

Run from the project root:  python -u Test/test_warpage.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Material import material
from Source.Physics.Warpage import PlateWarpage, cool_columns, curvature, full_widths, mirror, shrinkage_strain

START = time.perf_counter()
RHO, CP, K = 970.0, 2000.0, 0.22
ALPHA = K / (RHO * CP)


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def refined(cells):
    x = np.linspace(0.0, 1.0, cells + 1)
    return 1.0 - (1.0 - x) ** 1.6                          # (0 = midplane, 1 = wall), finer towards the wall


def test_cooling_against_the_series():

    """A slab of 2 mm (200 uniform cells), initially at 230 C, with its faces at 40 and 80 C (the wall at the face: htc = None): the temperature
    at alpha t / h^2 = 0.02, 0.1 and 0.4 against T_a + (T_b - T_a) xi + sum c_n sin(n pi xi) exp(-n^2 pi^2 alpha t / h^2), within 2e-3 of the
    difference (backward Euler, 2e-4 of the time scale per step)."""

    h, n = 2e-3, 200
    widths = np.full((1, n), h / n)
    T0, Ta, Tb = 230.0, 40.0, 80.0
    xi = (np.arange(n) + 0.5) / n
    worst = 0.0
    T = np.full((1, n), T0)
    done = 0.0
    for tau in (0.02, 0.1, 0.4):
        t = tau * h ** 2 / ALPHA
        T, _ = cool_columns(T, widths, RHO * CP, K, Ta, Tb, duration=t - done, dt=2e-4 * h ** 2 / ALPHA)
        done = t
        exact = Ta + (Tb - Ta) * xi
        for m in range(1, 400):
            c = (2.0 / (m * np.pi)) * ((T0 - Ta) * (1 - (-1) ** m) - (Tb - Ta) * (-1) ** (m + 1))
            exact = exact + c * np.sin(m * np.pi * xi) * np.exp(-m ** 2 * np.pi ** 2 * tau)
        worst = max(worst, np.max(np.abs(T[0] - exact)) / (T0 - Ta))
    note(f"largest difference with the series {worst:.1e} of the initial difference")
    assert worst < 2e-3


def test_pvt_strain():

    """The isotropic contraction of POLYFORT (Tait): zero at room temperature, (1 + eps)^3 = v(T_room) / v(T) exactly, negative and growing with T up to
    the melt (cubic root of the volumetric shrinkage of about 14 % from 230 C to room temperature)."""

    pvt = material.from_file('POLYFORT_FPP30GFC_K1079').pvt
    T = np.array([25.0, 60.0, 100.0, 130.0, 180.0, 230.0])
    eps = shrinkage_strain(pvt, T)
    v = np.asarray(pvt.specific_volume(1e5, T))
    v_room = float(pvt.specific_volume(1e5, 25.0))
    err = np.max(np.abs((1 + eps) ** 3 - v_room / v))
    note("eps*: " + ", ".join(f"{t:.0f} C {e * 100:.2f} %" for t, e in zip(T, eps)) + f"; volume ratio {err:.1e}")
    assert abs(eps[0]) < 1e-15 and err < 1e-14 and np.all(np.diff(eps) < 0) and -0.06 < eps[-1] < -0.03


def test_plate_curvature_against_the_formula():

    """A free plate 60 x 40 x 2 mm of hex27 (2 x 2 in plan, 24 layers as the cells of the column) with a through-thickness eigenstrain that is not
    linear (a face hotter than the other and a core hotter than both): the curvature of its midline against k = integral eps z dz / integral
    z^2 dz (0.5 %), and the symmetric profile does not bend (1e-4 of the other) while the mirrored one bends the other way."""

    e = refined(12)
    widths = full_widths(e, 2e-3)
    z = np.cumsum(widths) - 0.5 * widths - 1e-3
    eps = -0.01 - 0.004 * (z / 1e-3) + 0.006 * (1.0 - (z / 1e-3) ** 2)            # not linear
    plate = PlateWarpage(60e-3, 40e-3, widths)
    k_exact, e0 = curvature(eps, widths)
    plate.set_profile(eps)
    plate.solve()
    k_fe = plate.curvature()
    symmetric = 0.5 * (eps + eps[::-1])
    plate.set_profile(symmetric)
    plate.solve()
    k_sym = plate.curvature()
    plate.set_profile(eps[::-1])
    plate.solve()
    k_mirror = plate.curvature()
    note(f"curvature {k_fe:.4f} 1/m (formula {k_exact:.4f}, {abs(k_fe / k_exact - 1):.1e}); symmetric {k_sym:.1e}; mirrored {k_mirror:.4f}; mean strain {e0:.4f}")
    assert abs(k_fe / k_exact - 1.0) < 5e-3 and abs(k_sym) < 1e-4 * abs(k_fe) and abs(k_mirror + k_fe) < 5e-3 * abs(k_fe)


def test_whole_chain():

    """The melt (230 C, POLYFORT, 2 mm, 24 cells) cooled in a mold with the halves at 40 and 80 C (htc 3000) until its core reaches 130 C, then free
    to cool to 25 C: the PVT strain of every layer, the plate as a solid. The curvature of the solid is that of the formula (0.5 %); the plate bends
    with its hot face inside (concave there) and its warpage grows with the difference of temperature between the halves (it is zero with equal
    halves)."""

    pvt = material.from_file('POLYFORT_FPP30GFC_K1079').pvt
    e = refined(12)
    widths = full_widths(e, 2e-3)[None, :]
    results = {}
    for Ta, Tb in ((60.0, 60.0), (40.0, 80.0), (30.0, 90.0)):
        T = mirror(np.full((1, 12), 230.0))
        T, t_cool = cool_columns(T, widths, RHO * CP, K, Ta, Tb, htc_a=3000.0, htc_b=3000.0, dt=0.05, until=lambda c: c[0, 11:13].max() <= 130.0)
        eps = shrinkage_strain(pvt, T[0])
        plate = PlateWarpage(60e-3, 40e-3, widths[0], E=1.5e9, nu=0.38)
        plate.set_profile(eps)
        plate.solve()
        k_exact, _ = curvature(eps, widths[0])
        results[(Ta, Tb)] = (t_cool, T[0, 0], T[0, -1], k_exact, plate.curvature(), plate.deflection())
    note("; ".join(f"halves {a:.0f}/{b:.0f} C: cooling {r[0]:.1f} s, faces {r[1]:.0f}/{r[2]:.0f} C, k {r[4]:.3f} 1/m (formula {r[3]:.3f}), corners {r[5] * 1e3:+.3f} mm"
                   for (a, b), r in results.items()))
    for r in results.values():
        assert abs(r[4] - r[3]) <= 5e-3 * abs(r[3]) + 1e-4
    equal, small, big = results[(60.0, 60.0)], results[(40.0, 80.0)], results[(30.0, 90.0)]
    assert abs(equal[4]) < 1e-4 and small[5] > 0 and big[5] > small[5]
    assert abs(equal[5]) < 1e-6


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
