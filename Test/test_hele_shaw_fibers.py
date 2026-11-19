"""Orientation of fibres in the Hele-Shaw filling (HeleShawFilling.setFibers, Source/Physics/FiberOrientation.py): a strip of a Newtonian melt
filled at constant flow rate with fibres in the flow. In simple shear the Folgar-Tucker equation is homogeneous in the shear rate, so the
cells that have sheared enough, near the gate, are at the steady state of the equation whatever their shear rate: compared with the steady
state integrated by solve_ivp (the same equation, the sign of the shear of the half gap). Also: the tensors stay symmetric with trace 1,
the thickness average is a tensor of trace 1, the cells at rest (frozen layer) keep what they had, and the melt that enters carries its
tensor (a gate with aligned fibres).

Run from the project root:  python -u Test/test_hele_shaw_fibers.py
"""

import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Physics.HeleShaw import HeleShawFilling
from Source.Physics.FiberOrientation import FolgarTucker, velocity_gradient_shear
from Source.enums import ElementType

START = time.perf_counter()
MU, H = 1000.0, 2e-3
RHO, CP, KT = 1000.0, 2000.0, 0.2


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def newtonian(g2, T):
    return MU + 0 * g2 + 0 * T


def strip_filling(model, A0=None, length=0.06, width=0.006, nx=60, fill_time=1.0, cold=False, gap=H):
    mesh = Mesh()
    mesh.generate2DMesh((length, width), (nx, 3), ElementType.quadrilateral)
    gate = mesh.boundary_edges(lambda x, y: x < 1e-9 * length)
    fill = HeleShawFilling(mesh, gap, newtonian, T=230.0)
    fill.setThermal(230.0, 50.0 if cold else 230.0, RHO, CP, KT, htc=None if not cold else 5000.0, T_noflow=120.0 if cold else None, cells=20,
                    viscous_heating=False)
    fill.addGate(gate, float(np.sum(fill.volume)) / fill_time)
    fill.setFibers(model, A0)
    return fill


def steady_reference(model, gamma):
    L = velocity_gradient_shear(np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), -gamma)
    sol = solve_ivp(lambda _, a: model.rate(a.reshape(3, 3), L).ravel(), (0.0, 400.0 / gamma), (np.eye(3) / 3).ravel(), method='DOP853',
                    rtol=1e-12, atol=1e-14)
    return sol.y[:, -1].reshape(3, 3)


def test_steady_state_near_the_gate():

    """Newtonian strip 60 x 6 x 0.5 mm, 1 s, r = 10, C_I = 0.1: in simple shear the equation is homogeneous in the shear rate, so the cells
    that have sheared enough are at its steady state whatever the shear rate. The cells of the nodes with 4 mm < x < 8 mm and zeta = z / b
    between 0.35 and 0.75 (a strain of 13 or more by the travel from the gate, and flushed by the flow after the front) are compared with the
    steady state integrated by solve_ivp, to 5e-3 in each component of A; the tensors symmetric with trace 1 (1e-12), the eigenvalues in [0, 1]."""

    model = FolgarTucker(10.0, C_I=0.1, max_strain=0.2)
    fill = strip_filling(model, gap=0.5e-3)
    fill.fill(progress=False, batch=0.1)
    A = fill.orientation()                                                      # (n, 20, 3, 3)
    x = fill.xy[:, 0]
    near = np.flatnonzero((x > 0.004) & (x < 0.008))
    ref = steady_reference(model, 100.0)
    cells = np.arange(7, 15)                                                    # zeta = (j + 0.5) / 20
    err = np.max(np.abs(A[np.ix_(near, cells)] - ref))
    sym = np.max(np.abs(A - np.swapaxes(A, -1, -2)))
    tr = np.max(np.abs(np.trace(A, axis1=-2, axis2=-1) - 1.0))
    w = np.linalg.eigvalsh(A)
    note(f"{len(fill.history)} steps; against the steady state {err:.1e} (A_xx {ref[0, 0]:.4f}, A_xz {ref[0, 2]:.4f}); symmetry {sym:.1e}, trace {tr:.1e}, "
         f"eigenvalues in [{w.min():.1e}, {w.max():.4f}]")
    assert err < 5e-3 and sym < 1e-12 and tr < 1e-12 and w.min() > -1e-9 and w.max() < 1.0


def test_profile_and_average():

    """The profile across the gap at x = 10 mm: the fibres in the cells with the strong shear are aligned with the flow (A_xx above 0.8 from the cell at zeta = 0.4), the thickness
    average and the flow-weighted one are tensors of trace 1 and the principal direction of the average is the flow (|e_x| > 0.98)."""

    model = FolgarTucker(10.0, C_I=0.005, max_strain=0.2)
    fill = strip_filling(model)
    fill.fill(progress=False, batch=0.1)
    i = int(np.argmin(np.abs(fill.xy[:, 0] - 0.01) + np.abs(fill.xy[:, 1] - 0.003)))
    A = fill.orientation()[i]
    Axx = A[:, 0, 0]
    out = []
    for weight in ('thickness', 'flow'):
        M = fill.mean_orientation(weight)[i]
        w, v = np.linalg.eigh(M)
        out.append((abs(np.trace(M) - 1.0), abs(v[0, -1])))
    note(f"A_xx across the half gap {np.array2string(Axx[::4], precision=3)}; averages: trace errors {out[0][0]:.1e}, {out[1][0]:.1e}; direction {out[0][1]:.4f}, {out[1][1]:.4f}")
    assert np.all(Axx[8:] > 0.8) and all(o[0] < 1e-12 and o[1] > 0.98 for o in out)


def test_aligned_gate_and_frozen_layer():

    """Fibres that enter aligned with the flow (A0 = e e) through a strip with a cold wall (frozen layer, T_noflow = 120 C): the tensors keep the
    trace 1 and stay symmetric; the cells below T_noflow do not flow, so one more orientation step of the last flow leaves them exactly as they
    were while the cells that flow change; a gate with the melt at rest (before any flow) leaves A0 everywhere."""

    model = FolgarTucker(10.0, C_I=0.01, max_strain=0.2)
    A0 = np.diag([1.0, 0.0, 0.0])
    fill = strip_filling(model, A0=A0, cold=True, fill_time=2.0)
    assert np.max(np.abs(fill.orientation() - A0)) == 0.0
    fill.fill(progress=False, batch=0.1)
    frozen = fill._frozen_cells(fill.T, fill.crystallinity())
    before = fill.A6.copy()
    active = np.ones(len(fill.disc.conn), dtype=bool)
    fill._advance_orientation(1e-3, active, fill.thermal['weights'] * active[:, None])
    moved = np.max(np.abs(fill.A6 - before), axis=2)
    A = fill.orientation()
    tr = np.max(np.abs(np.trace(A, axis1=-2, axis2=-1) - 1.0))
    sym = np.max(np.abs(A - np.swapaxes(A, -1, -2)))
    note(f"{int(frozen.sum())} frozen cells moved by {np.max(moved[frozen]):.1e}, the others by up to {np.max(moved[~frozen]):.1e}; trace {tr:.1e}, symmetry {sym:.1e}")
    assert frozen.sum() > 0 and np.max(moved[frozen]) == 0.0 and np.max(moved[~frozen]) > 1e-6 and tr < 1e-12 and sym < 1e-12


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
