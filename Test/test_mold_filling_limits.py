"""Block 9 of docs/PLAN_LIMITACIONES.md: the error of the wall of the multiphase filling, measured. The level set conserves the mass (what enters), but the flow sees the
wall nodes at the mean of their neighbours, so it sees more melt than the level set holds: the front of the flow is ahead by about h / H, first order.

Run from the project root:  python Test/test_mold_filling_limits.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from test_mold_filling import slit, fill, pressure_slope, front_mean, H, U


def measure_row(filling, front, p, t):

    history = filling.history                                                      # one more step than the front (the last has no on_step)
    n = len(front)
    dt = np.diff(np.r_[0.0, [h['t'] for h in history]])
    entered = float(np.sum([h['flow_in'] * d for h, d in zip(history, dt)]))
    initial = history[0]['volume'] - history[0]['flow_in'] * dt[0]
    mass = (history[-1]['volume'] - initial) / entered - 1.0                      # the level set itself
    seen = (history[-1]['volume_seen'] - initial) / entered - 1.0                  # what the flow sees
    speed = (front[-1] - front[n // 4]) / (t[-1] - t[n // 4]) / U
    slope = pressure_slope(front, p) / (12 * 2.0 * U / H ** 2) - 1.0
    return dict(mass=mass, seen=seen, speed=speed, slope=slope, report=filling.wall_excess(entered), steps=len(history))


def segment_slopes(filling_data, starts=(0.4, 0.7, 1.0), length=0.5):
    front, p = filling_data
    return [np.polyfit(front[(front > a) & (front < a + length)], p[(front > a) & (front < a + length)], 1)[0] / (12 * 2.0 * U / H ** 2) - 1.0
            for a in starts]


def test_the_wall_error_is_first_order_and_the_mass_is_exact():

    """Slit filled at a constant flow rate, 12 and 24 elements across: the integral of the level set follows what enters (1e-3) whatever the mesh, the melt that the flow
    sees is more by about 6 % and 3 % (first order: it halves with the mesh), and the slope of the pressure against the front is that of the lubrication to 5 %, in
    every stretch of the filling. wall_excess() reports the excess without knowing the answer. (With 8 to 10 elements the pressure against the front is not a
    straight line: its slope goes from -41 % to +27 % along the filling, so the +3.2 % of a global fit with 10 elements is a coincidence; see
    test_a_coarse_section_has_no_steady_slope.)"""

    rows = []
    for ny in (12, 24):
        filling, mesh = slit(ny, 1e-3)
        front, p, t = fill(filling, until_x=1.6)
        rows.append(dict(measure_row(filling, front, p, t), ny=ny, stretches=segment_slopes((front, p))))
    for r in rows:
        print(f"   {r['ny']:2d} elementos de alto: masa del conjunto de nivel {r['mass']:+.2%}, fundido que ve el flujo {r['seen']:+.2%} (wall_excess {r['report']:+.2%}), "
              f"velocidad del frente {r['speed']:.3f} U, pendiente de p {r['slope']:+.2%}, por tramos {np.round(r['stretches'], 3).tolist()}, {r['steps']} pasos")
        assert abs(r['mass']) < 2e-3
        assert abs(r['report'] - r['seen']) < 1e-9 and r['seen'] > 0
        assert abs(r['slope']) < 0.05 and max(abs(x) for x in r['stretches']) < 0.08

    excess = np.array([r['seen'] for r in rows])
    ratio = excess[0] / excess[1]
    print(f"   cociente del exceso al duplicar los elementos: {ratio:.2f}")
    assert 1.5 < ratio < 2.8                                                              # first order
    assert excess[-1] < 0.04


def test_a_coarse_section_has_no_steady_slope():

    """With 9 elements across the section the pressure against the front is not a straight line: the slope of its three stretches changes by more than 40 % of the
    lubrication (it is not a steady fountain flow yet), where with 12 it is steady to 8 %. The multiphase filling needs at least 12 elements across."""

    spread = {}
    for ny in (9, 12):
        filling, mesh = slit(ny, 1e-3)
        front, p, t = fill(filling, until_x=1.6)
        stretches = segment_slopes((front, p))
        spread[ny] = max(stretches) - min(stretches)
        print(f"   {ny} elementos: pendientes por tramos {np.round(stretches, 3).tolist()} (dispersion {spread[ny]:.2f})")
    assert spread[9] > 0.4 and spread[12] < 0.08


if __name__ == "__main__":
    tests = [test_the_wall_error_is_first_order_and_the_mass_is_exact, test_a_coarse_section_has_no_steady_slope]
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
