"""Orientation of short fibres (Source/Physics/FiberOrientation.py): the closures (contraction, symmetry, exact for the isotropic and the
aligned states), the Jeffery orbit of dilute fibres (A = p p against the vector equation integrated with solve_ivp, and its return after the
period 2 pi (r + 1/r) / gamma_dot), the sphere (xi = 0), whose Folgar-Tucker equation is linear, against its exact transient, the
stepper against solve_ivp with the hybrid closure, uniaxial elongation and a batch of states.

Run from the project root:  python -u Test/test_fiber_orientation.py
"""

import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Physics.FiberOrientation import (CONTRACTIONS, FolgarTucker, closure_hybrid, closure_linear, closure_quadratic,
                                              velocity_gradient_shear, eigen_orientation, from_voigt, to_voigt)

START = time.perf_counter()
E, NORMAL = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def random_state(rng):
    M = rng.normal(size=(3, 3))
    A = M @ M.T + 0.05 * np.eye(3)
    return A / np.trace(A)


def test_closures():

    """Contraction A4_ijkk = A_ij (1e-15) and the full symmetry of the three closures on random states; the linear one exact for A = I/3
    (A4 = (d d + d d + d d) / 15), the quadratic and the hybrid for A = p p (A4 = p p p p)."""

    rng = np.random.default_rng(3)
    worst_contraction, worst_symmetry, worst_full = 0.0, 0.0, 0.0
    for _ in range(20):
        A = random_state(rng)
        for closure in (closure_linear, closure_quadratic, closure_hybrid):
            A4 = closure(A)
            worst_contraction = max(worst_contraction, np.max(np.abs(np.einsum('ijkk->ij', A4) - A)))
            worst_symmetry = max(worst_symmetry, np.max(np.abs(A4 - np.einsum('ijkl->jikl', A4))), np.max(np.abs(A4 - np.einsum('ijkl->klij', A4))))
        A4 = closure_linear(A)                                              # only the linear closure is symmetric in all the indices
        worst_full = max(worst_full, np.max(np.abs(A4 - np.einsum('ijkl->ikjl', A4))), np.max(np.abs(A4 - np.einsum('ijkl->ilkj', A4))))
    I = np.eye(3)
    iso = (np.einsum('ij,kl->ijkl', I, I) + np.einsum('ik,jl->ijkl', I, I) + np.einsum('il,jk->ijkl', I, I)) / 15.0
    p = np.array([0.3, -0.5, 0.8]); p /= np.linalg.norm(p)
    A, pppp = np.outer(p, p), np.einsum('i,j,k,l->ijkl', p, p, p, p)
    e_iso = np.max(np.abs(closure_linear(I / 3) - iso))
    e_hyb_iso = np.max(np.abs(closure_hybrid(I / 3) - iso))
    e_al = max(np.max(np.abs(closure_quadratic(A) - pppp)), np.max(np.abs(closure_hybrid(A) - pppp)))
    note(f"contraction {worst_contraction:.1e}, symmetry in ij, kl and ij <-> kl {worst_symmetry:.1e} (linear, all indices {worst_full:.1e}); isotropic: linear {e_iso:.1e}, hybrid {e_hyb_iso:.1e}; aligned {e_al:.1e}")
    assert worst_contraction < 1e-14 and worst_symmetry < 1e-14 and worst_full < 1e-14 and e_iso < 1e-15 and e_hyb_iso < 1e-15 and e_al < 1e-15


def test_contractions_and_voigt():

    """A4 : D in closed form against the contraction of the 3x3x3x3 closures (a general D, not traceless: 1e-15); the six-component form
    (to_voigt, from_voigt) is the identity on symmetric tensors; a state does not depend on the others of its batch (exactly)."""

    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(20):
        A = random_state(rng)
        D = rng.normal(size=(3, 3)); D = D + D.T
        for name, closure in (('linear', closure_linear), ('quadratic', closure_quadratic), ('hybrid', closure_hybrid)):
            worst = max(worst, np.max(np.abs(CONTRACTIONS[name](A, D) - np.einsum('ijkl,kl->ij', closure(A), D))))
    A = random_state(rng)
    back = np.max(np.abs(from_voigt(to_voigt(A)) - A))
    model = FolgarTucker(8.0, C_I=0.01)
    states = np.array([random_state(rng) for _ in range(6)])
    shear = velocity_gradient_shear(E, NORMAL, np.array([2.0, 5.0, 90.0, 300.0, 7.0, 40.0]))
    alone = np.array([model.advance(states[i], shear[i], 0.2) for i in range(6)])
    together = model.advance(states, shear, 0.2)
    note(f"closed-form contraction {worst:.1e}; voigt round trip {back:.1e}; batch against alone {np.max(np.abs(alone - together)):.1e}")
    assert worst < 1e-15 and back == 0.0 and np.max(np.abs(alone - together)) == 0.0


def test_jeffery_orbit():

    """Dilute fibres (C_I = 0) of aspect ratio 5 in simple shear, from A = p p out of the flow plane's axes: A(t) = p(t) p(t) with p from the
    vector equation dp/dt = W p + xi (D p - (p.D.p) p) integrated by solve_ivp (1e-7), and after the period 2 pi (r + 1/r) / gamma_dot A
    is back at A(0) (1e-6)."""

    r, gamma = 5.0, 40.0
    model = FolgarTucker(r, C_I=0.0)
    L = velocity_gradient_shear(E, NORMAL, gamma)
    D, W = 0.5 * (L + L.T), 0.5 * (L - L.T)
    p0 = np.array([np.cos(0.6), np.sin(0.6), 0.0])
    period = 2.0 * np.pi * (r + 1.0 / r) / gamma
    times = np.linspace(0.0, period, 9)

    def vector(_, p):
        return W @ p + model.xi * (D @ p - (p @ D @ p) * p)

    sol = solve_ivp(vector, (0.0, period), p0, t_eval=times, rtol=1e-12, atol=1e-13)
    A, worst = np.outer(p0, p0), 0.0
    for k in range(1, len(times)):
        A = model.advance(A, L, times[k] - times[k - 1])
        p = sol.y[:, k]
        worst = max(worst, np.max(np.abs(A - np.outer(p, p))))
    back = np.max(np.abs(A - np.outer(p0, p0)))
    note(f"against the vector equation {worst:.1e}; back at the start after the period {back:.1e}")
    assert worst < 1e-7 and back < 1e-6


def test_sphere_transient():

    """A sphere (r = 1, xi = 0): the Folgar-Tucker equation is linear and B = A - I/3 obeys dB/dt = W B - B W - 6 C_I gamma_dot B, so
    B(t) = exp(-6 C_I gamma_dot t) R B0 R^T with R = exp(W t): the stepper against it from an oriented state, at 3 times (1e-9); the steady
    state is isotropic."""

    from scipy.linalg import expm
    C_I, gamma = 0.02, 30.0
    model = FolgarTucker(1.0, C_I=C_I)
    L = velocity_gradient_shear(E, NORMAL, gamma)
    W = 0.5 * (L - L.T)
    A0 = np.array([[0.6, 0.15, 0.0], [0.15, 0.3, 0.0], [0.0, 0.0, 0.1]])
    B0 = A0 - np.eye(3) / 3
    worst, A = 0.0, A0
    times = [0.01, 0.03, 0.1]
    previous = 0.0
    for t in times:
        A = model.advance(A, L, t - previous)
        previous = t
        R = expm(W * t)
        exact = np.eye(3) / 3 + np.exp(-6.0 * C_I * gamma * t) * R @ B0 @ R.T
        worst = max(worst, np.max(np.abs(A - exact)))
    final = model.advance(A, L, 500.0 / gamma)
    note(f"against the exact transient {worst:.1e}; steady state {np.max(np.abs(final - np.eye(3) / 3)):.1e} from isotropic")
    assert worst < 1e-9 and np.max(np.abs(final - np.eye(3) / 3)) < 1e-9


def test_stepper_against_solve_ivp():

    """Folgar-Tucker with the hybrid closure (r = 20, C_I = 0.01, simple shear), from the isotropic state to 40 units of strain: the stepper
    against solve_ivp (DOP853, 1e-12) to 1e-7, the trace 1, the eigenvalues in [0, 1] and the principal direction near the flow."""

    model = FolgarTucker(20.0, C_I=0.01)
    gamma = 100.0
    L = velocity_gradient_shear(E, NORMAL, gamma)
    t_end = 40.0 / gamma
    sol = solve_ivp(lambda _, a: model.rate(a.reshape(3, 3), L).ravel(), (0.0, t_end), (np.eye(3) / 3).ravel(), method='DOP853', rtol=1e-12, atol=1e-14)
    ref = sol.y[:, -1].reshape(3, 3)
    A = model.advance(np.eye(3) / 3, L, t_end)
    w, v = np.linalg.eigh(A)
    err = np.max(np.abs(A - ref))
    note(f"against solve_ivp {err:.1e}; trace {np.trace(A):.15f}; eigenvalues {w.round(4)}; principal direction {np.abs(v[:, -1]).round(3)}")
    assert err < 1e-7 and abs(np.trace(A) - 1.0) < 1e-14 and w.min() > -1e-9 and w.max() < 1.0 and abs(v[0, -1]) > 0.9


def test_elongation_and_batch():

    """Uniaxial elongation of rods (r = 10, C_I = 0) along x aligns them with it (A_xx > 0.99 after 10 units of strain) and an aligned
    state does not move; a batch of 50 states advances as each one alone (1e-14)."""

    model = FolgarTucker(10.0)
    eps = 20.0
    L = np.diag([eps, -eps / 2, -eps / 2])
    A = model.advance(np.eye(3) / 3 + 0.02 * np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]]), L, 10.0 / eps)
    aligned = model.advance(np.diag([1.0, 0.0, 0.0]), L, 1.0 / eps)
    rng = np.random.default_rng(5)
    states = np.array([random_state(rng) for _ in range(50)])
    shear = velocity_gradient_shear(E, NORMAL, np.linspace(5.0, 80.0, 50))
    both = FolgarTucker(8.0, C_I=0.005).advance(states, shear, 0.3)
    one = np.array([FolgarTucker(8.0, C_I=0.005).advance(states[i], shear[i], 0.3) for i in range(50)])
    worst = np.max(np.abs(both - one))
    note(f"A_xx after the elongation {A[0, 0]:.5f}; aligned state moved by {np.max(np.abs(aligned - np.diag([1.0, 0, 0]))):.1e}; batch against one by one {worst:.1e}")
    assert A[0, 0] > 0.99 and np.max(np.abs(aligned - np.diag([1.0, 0, 0]))) < 1e-12
    assert worst < 1e-14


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
