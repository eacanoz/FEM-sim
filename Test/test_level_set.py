"""Stage M1 of the multiphase plan (docs/PLAN_MULTIFASE.md): conservative level set. Profile, reinitialization, normal and curvature,
translation, reversal and the slotted disk of Zalesak (1979), on quadrilaterals and triangles.

Run from the project root:  python Test/test_level_set.py
"""

import os
import sys
import traceback

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Physics.LevelSet import LevelSet
from Source.enums import ElementType


def unit_square(n, element=ElementType.quadrilateral):
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (n, n), element)
    return mesh


def circle(R, center=(0.5, 0.5)):
    return lambda x, y: R - np.hypot(x - center[0], y - center[1])


def l1(ls, a, b):
    return float(np.einsum('eg,eg->', ls.disc.detJw, np.abs(ls.disc.interpolate(a - b))))


def slotted_disk(x, y):

    """Zalesak: disk of radius 0.15 at (0.5, 0.75) with a slot of width 0.05 and depth 0.25 (signed distance by min of the pieces)."""

    disk = 0.15 - np.hypot(x - 0.5, y - 0.75)
    qx, qy = np.abs(x - 0.5) - 0.025, np.abs(y - 0.7) - 0.1
    box = -(np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0))
    return np.minimum(disk, -box)


def rotation(ls):
    xy = ls.disc.node_xy
    return np.stack([-(xy[:, 1] - 0.5), xy[:, 0] - 0.5], axis=1)


def test_profile_volume_length_and_thickness():

    """A circle: area and length of the profile with the O(h^2) of the integration; thickness eps; the distance comes back from the profile."""

    R = 0.2
    ls = LevelSet(unit_square(64))
    ls.set_signed_distance(circle(R))
    v, s, t = ls.volume(), ls.interface_length(), ls.thickness()
    print(f"   area {v / (np.pi * R ** 2) - 1:+.2e}, length {s / (2 * np.pi * R) - 1:+.2e}, thickness / eps {t / ls.epsilon:.3f}")
    assert abs(v / (np.pi * R ** 2) - 1) < 1e-2 and abs(s / (2 * np.pi * R) - 1) < 1e-2 and abs(t / ls.epsilon - 1) < 0.15
    near = np.abs(circle(R)(*ls.disc.node_xy.T)) < 5 * ls.epsilon
    assert np.abs(ls.signed_distance() - circle(R)(*ls.disc.node_xy.T))[near].max() < 1e-9


def test_normal_and_curvature_of_a_circle():

    """The recovered normal is radial and the curvature is 1 / R near the interface (positive: the phase 1 is convex)."""

    R = 0.2
    ls = LevelSet(unit_square(64))
    ls.set_signed_distance(circle(R))
    near = ls.delta() > 0.5 * ls.delta().max()
    xy = ls.disc.node_xy
    radial = (xy - 0.5) / np.maximum(np.linalg.norm(xy - 0.5, axis=1, keepdims=True), 1e-12)
    cos = np.einsum('na,na->n', -ls.normal(), radial)[near]                  # outward normal = -normal
    kappa = ls.curvature()[near]
    print(f"   cos min {cos.min():.5f}, kappa mean {kappa.mean() * R:.4f} (std {kappa.std() * R:.3f})")
    assert cos.min() > 0.999 and abs(kappa.mean() * R - 1) < 0.02 and kappa.std() * R < 0.1


def test_reinitialization_restores_the_profile_and_keeps_the_integral():

    """A profile three times too thick goes back to the thickness eps in a few reinitializations, and the integral of phi does not change."""

    R = 0.2
    ls = LevelSet(unit_square(48))
    ls.epsilon, e0 = 3 * ls.epsilon, ls.epsilon
    ls.set_signed_distance(circle(R))
    ls.epsilon = e0
    v0 = ls.volume()
    print(f"   start: thickness / eps {ls.thickness() / e0:.2f}")
    for _ in range(6):
        ls.reinitialize(steps=10)
    print(f"   after 60 steps: thickness / eps {ls.thickness() / e0:.3f}, integral {ls.volume() / v0 - 1:+.1e}")
    assert abs(ls.volume() / v0 - 1) < 1e-12
    assert abs(ls.thickness() / e0 - 1) < 0.2
    # the integral is what is kept, and the thick profile holds extra mass outside the circle: the thin one has the circle of that area
    length = ls.interface_length() / (2 * np.sqrt(np.pi * v0))
    print(f"   length against the circle of the conserved area: {length - 1:+.3e}")
    assert abs(length - 1) < 0.02


def test_reinitialization_of_the_steady_profile_does_nothing():

    ls = LevelSet(unit_square(48))
    ls.set_signed_distance(circle(0.2))
    before = ls.phi.copy()
    ls.reinitialize(steps=5)
    print(f"   max change {np.abs(ls.phi - before).max():.2e}")
    assert np.abs(ls.phi - before).max() < 0.02


def test_translation_on_quads_and_triangles():

    """Uniform velocity (1, 0.5) for 0.2: the circle arrives at its place; the L1 error of phi shrinks with the mesh."""

    R, shift = 0.15, np.array([0.2, 0.1])
    errors = {}
    for element in (ElementType.quadrilateral, ElementType.triangle):
        for n in (24, 48):
            ls = LevelSet(unit_square(n, element))
            ls.set_signed_distance(circle(R, (0.35, 0.4)))
            v0 = ls.volume()
            n_steps = 2 * n
            ls.march(np.tile([1.0, 0.5], (ls.n, 1)), 0.2 / n_steps, n_steps)
            exact = LevelSet(unit_square(n, element))
            exact.set_signed_distance(circle(R, (0.35 + shift[0], 0.4 + shift[1])))
            errors[(element, n)] = l1(ls, ls.phi, exact.phi) / v0
            print(f"   {element.name:13s} n = {n}: L1 {errors[(element, n)]:.3e}, area {ls.volume() / v0 - 1:+.1e}")
            assert abs(ls.volume() / v0 - 1) < 1e-3
        assert errors[(element, 48)] < 0.8 * errors[(element, 24)] and errors[(element, 48)] < 0.05


def test_a_time_dependent_velocity_brings_the_circle_back():

    """u(t) = (amp cos(2 pi t / T), 0): the displacement, the integral of u, is zero over [0, T] and the circle comes back."""

    T, n = 1.0, 48
    ls = LevelSet(unit_square(n))
    ls.set_signed_distance(circle(0.15, (0.5, 0.5)))
    phi0, v0 = ls.phi.copy(), ls.volume()
    velocity = lambda t: np.tile([0.6 * np.cos(2 * np.pi * t / T), 0.0], (ls.n, 1))
    ls.march(velocity, T / 160, 160)
    err = l1(ls, ls.phi, phi0) / v0
    print(f"   L1 after the return: {err:.3e}, area {ls.volume() / v0 - 1:+.1e}")
    assert err < 0.12 and abs(ls.volume() / v0 - 1) < 1e-3


def zalesak(n, n_steps, element=ElementType.quadrilateral):
    ls = LevelSet(unit_square(n, element))
    ls.set_signed_distance(slotted_disk)
    phi0, v0 = ls.phi.copy(), ls.volume()
    ls.march(rotation(ls), 2 * np.pi / n_steps, n_steps)
    return l1(ls, ls.phi, phi0) / v0, ls.volume() / v0 - 1, ls.thickness() / ls.epsilon


def test_zalesak_slotted_disk_one_revolution():

    """One full revolution (angular velocity 1) of the slotted disk, reinitializing every step: the shape error (L1 of phi over the area of the
    disk) shrinks with the mesh, the area changes by less than 1 % and the thickness of the profile stays near eps."""

    results = {}
    for n, steps in ((32, 200), (48, 300)):
        results[n] = zalesak(n, steps)
        print(f"   {n}x{n}, {steps} steps: L1/area {results[n][0]:.3f}, area {results[n][1]:+.2e}, thickness / eps {results[n][2]:.2f}")
        assert abs(results[n][1]) < 0.01 and abs(results[n][2] - 1) < 0.2
    assert results[48][0] < results[32][0] and results[48][0] < 0.15


def test_zalesak_on_triangles():

    err, volume, thickness = zalesak(40, 250, ElementType.triangle)
    print(f"   triangles 40x40: L1/area {err:.3f}, area {volume:+.2e}, thickness / eps {thickness:.2f}")
    assert err < 0.25 and abs(volume) < 0.02


def test_inflow_value_is_held():

    """A fixed value at the nodes of the inflow wall: phi = 1 enters with u = (1, 0) and fills the channel after the time to cross it."""

    ls = LevelSet(unit_square(32))
    xy = ls.disc.node_xy
    inflow = np.flatnonzero(xy[:, 0] < 1e-9)
    ls.set_field(np.zeros(ls.n))
    velocity = np.tile([1.0, 0.0], (ls.n, 1))
    ls.march(velocity, 1.0 / 100, 130, reinit_every=0, fixed=(inflow, np.ones(len(inflow))))
    print(f"   mean phi {ls.phi.mean():.3f}, min {ls.phi.min():.3f}, max {ls.phi.max():.3f}")
    assert np.allclose(ls.phi[inflow], 1.0) and ls.phi[xy[:, 0] < 0.8].min() > 0.95


if __name__ == "__main__":
    tests = [test_profile_volume_length_and_thickness, test_normal_and_curvature_of_a_circle,
             test_reinitialization_restores_the_profile_and_keeps_the_integral, test_reinitialization_of_the_steady_profile_does_nothing,
             test_translation_on_quads_and_triangles, test_a_time_dependent_velocity_brings_the_circle_back,
             test_zalesak_slotted_disk_one_revolution, test_zalesak_on_triangles, test_inflow_value_is_held]
    failed = 0
    for t in tests:
        try:
            t()
            print("PASS ", t.__name__, flush=True)
        except Exception as e:
            traceback.print_exc()
            failed += 1
            print("FAIL ", t.__name__, repr(e), flush=True)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
