"""The parison of extrusion blow molding (stage S4 of docs/PLAN_SOPLADO.md): the swell at an annular die (Source/Physics/FreeSurface.py
AnnularFreeSurface, Source/Pre_processing/AnnularDie.py) and the sag, thickness programming and hand-over to the membrane (Source/Physics/Parison.py).

Swell: a plug flow does not swell; a thin annulus tends to the plane slit as its radius grows (the same lip refinement); the swells do not change
with the length of the extrudate. Sag: the Newtonian parison against the exact sag under its own weight (first order in time) and its rupture
time; the elastic limit against the algebraic equilibrium of every slice; a fast Maxwell melt equal to the Newtonian one. Programming and hand-
over: the sections that leave the die, the volume, the membrane built on the hanging parison (thickness, volume converging with the elements,
the conformation), and the whole chain blown into a mold.

Run from the project root:  python -u Test/test_parison.py
"""

import logging
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.FreeSurface import AnnularFreeSurface
from Source.Physics.Membrane import MoldProfile, ViscoelasticLaw
from Source.Physics.Parison import Parison
from Source.Pre_processing.AnnularDie import annular_die_mesh, annular_poiseuille
from Source.enums import StudyType, ProblemType
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)
START = time.perf_counter()


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


# ----- swell at the annular die -----

def annular(Ri, Ro, L2=20.0, slip=False, lip=0.05, far=0.3):

    """Newtonian flow from an annular die of gap 2 (the half-gap 1 of the plane test), die 10 long, extrudate L2, refined at the lips."""

    mesh = annular_die_mesh(Ri, Ro, 10.0, L2, lip, far, dist_min=0.02, dist_max=2.0)
    model = Model(name='parison', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=1.0), psc=ff, axisymmetric=True)
    flow = model.physics
    if slip:
        flow.addBC_VelocityEdges(mesh.boundary_edges('inlet'), lambda x, y: (0.0, 1.0))
        flow.addBC_SymmetryEdges(mesh.boundary_edges('inner_wall'))
        flow.addBC_SymmetryEdges(mesh.boundary_edges('outer_wall'))
    else:
        u = annular_poiseuille(Ri, Ro)
        flow.addBC_VelocityEdges(mesh.boundary_edges('inlet'), lambda x, y: (0.0, float(u(x))))
        flow.addBC_NoSlipEdges(mesh.boundary_edges('inner_wall'))
        flow.addBC_NoSlipEdges(mesh.boundary_edges('outer_wall'))
    flow.addBC_OutletEdges(mesh.boundary_edges('outlet'), 0.0)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear)
    surface = AnnularFreeSurface(model, mesh.boundary_edges('inner_surface'), mesh.boundary_edges('outer_surface'), lip=0.0)
    converged = surface.solve(max_iterations=40, tol=1e-6, progress=False)
    leak = (flow.flowRate(mesh.boundary_edges('inner_surface')) + flow.flowRate(mesh.boundary_edges('outer_surface'))) / \
        -flow.flowRate(mesh.boundary_edges('inlet'))
    return surface, converged, leak


def test_annular_plug_flow_does_not_swell():

    """Plug flow in an annular die without friction (Ri = 4, Ro = 6): neither surface moves."""

    surface, converged, leak = annular(4.0, 6.0, slip=True)
    sw = np.array(surface.swell())
    note(f"flujo tapón: hinchamientos {np.abs(sw - 1).max():.1e} de 1")
    assert converged and np.max(np.abs(sw - 1.0)) < 1e-9


def test_annular_swell_tends_to_the_plane_slit():

    """Thin annuli of gap 2 at mean radius 21, 41 and 81: the thickness swell tends to that of the plane slit of half-height 1 on the same lip
    refinement (FreeSurface, Test/test_free_surface.py), the difference falling with the radius; the flow through the surfaces is 1e-4 of the
    flow rate. The mean radius moves out by about 0.4 half-gaps (the annulus is not symmetric about its mean radius); no reference for it."""

    from test_free_surface import newtonian
    plane = newtonian(False)[0].swell()
    rows = []
    for Ri in (20.0, 40.0, 80.0):
        surface, converged, leak = annular(Ri, Ri + 2.0)
        sw = surface.swell()
        _, ri, _, ro = surface.radii()
        rows.append((Ri + 1.0, sw[0], abs(sw[0] - plane), 0.5 * (ri[-1] + ro[-1]) - (Ri + 1.0), leak))
        assert converged and abs(leak) < 1e-3
    note(f"ranura plana: {plane:.5f}; " + "; ".join(f"R = {R:.0f}: espesor {s:.5f} (diferencia {d:.1e}), radio medio +{m:.3f}" for R, s, d, m, _ in rows))
    d = [r[2] for r in rows]
    assert d[0] > d[1] > d[2] and d[2] < 3e-3


def test_annular_swell_does_not_depend_on_the_extrudate_length():

    """Ri = 4, Ro = 6 with an extrudate 20 and 40 long: the swells of the thickness, of the outer and inner diameters and of the mean radius
    agree to 5e-4."""

    a = np.array(annular(4.0, 6.0, L2=20.0)[0].swell())
    b = np.array(annular(4.0, 6.0, L2=40.0)[0].swell())
    note(f"Ri/Ro = 2/3: espesor {a[0]:.5f}, diámetro exterior {a[1]:.5f}, interior {a[2]:.5f}, radio medio {a[3]:.5f}; "
         f"con el extrudado doble, diferencia {np.max(np.abs(a - b)):.1e}")
    assert np.max(np.abs(a - b)) < 5e-4


# ----- sag -----

ETA, RHO, Q, RD, GAP = 1e3, 750.0, 2e-6, 0.02, 2e-3
A0 = 2.0 * np.pi * RD * GAP
K_SAG = RHO * 9.81 * Q / (3.0 * ETA * A0)                              # lambda = 1 / (1 - K tau (t - tau)) for the slice that left at tau


def test_newtonian_sag_exact():

    """Newtonian parison (eta = 1000 Pa s, 2 cm3/s through a die of radius 20 mm and gap 2 mm) after 4 s: the stretch of every slice against
    1 / (1 - K tau (t - tau)) and the length against its integral; the error halves with the step (0.04, 0.02, 0.01 s); the volume is the
    extruded one to round-off."""

    t_end = 4.0
    exact = lambda tau: 1.0 / (1.0 - K_SAG * tau * (t_end - tau))
    L = quad(lambda tau: Q / A0 * exact(tau), 0.0, t_end, epsabs=0, epsrel=1e-12)[0]
    rows = []
    for dt in (0.04, 0.02, 0.01):
        p = Parison(RD, GAP, Q, ViscoelasticLaw(0.0, 1.0, eta_s=ETA), RHO).extrude(t_end, dt)
        rows.append((dt, np.max(np.abs(p.lam / exact(p.born) - 1.0)), abs(p.length() / L - 1.0), abs(p.volume() / (Q * t_end) - 1.0)))
        assert rows[-1][3] < 1e-13
    note(f"largo {L * 1e3:.3f} mm (sin descuelgue {Q * t_end / A0 * 1e3:.3f}); errores de lambda y del largo: "
         + "; ".join(f"dt {dt}: {a:.1e}, {b:.1e}" for dt, a, b, _ in rows))
    for (_, a0, b0, _), (_, a1, b1, _) in zip(rows[:-1], rows[1:]):
        assert 1.8 < a0 / a1 < 2.2 and 1.8 < b0 / b1 < 2.2
    assert rows[-1][1] < 5e-4


def test_newtonian_sag_rupture():

    """The oldest slices carry the most weight for the longest time: the first to break is the one that left at t/2, when K t^2 / 4 = 1. The
    parison holds at 0.95 of that time and breaks before 1.05 of it."""

    eta = 100.0
    k = RHO * 9.81 * Q / (3.0 * eta * A0)
    t_break = 2.0 / np.sqrt(k)
    law = ViscoelasticLaw(0.0, 1.0, eta_s=eta)
    p = Parison(RD, GAP, Q, law, RHO).extrude(0.95 * t_break, t_break / 400)
    held = p.lam.max()
    try:
        Parison(RD, GAP, Q, law, RHO).extrude(1.05 * t_break, t_break / 400)
        broke = False
    except RuntimeError:
        broke = True
    note(f"rotura a t = {t_break:.3f} s; a 0.95 de ese tiempo, lambda máximo {held:.2f}; a 1.05 se rompe: {broke}")
    assert broke and np.isfinite(held) and held > 5.0


def test_sag_limits_of_the_melt():

    """The elastic limit (lam = 1e12 s, G = 2 kPa, no solvent): every slice in equilibrium G (lambda - lambda^-2) = F / A0 (to 1e-10, whatever
    the history); a Maxwell melt with lam = 1e-4 s and G lam = eta: the stretches of the Newtonian one to 1e-3."""

    G = 2e3
    p = Parison(RD, GAP, Q, ViscoelasticLaw(G, 1e12), RHO).extrude(3.0, 0.02)
    err = np.max(np.abs(G * (p.lam - p.lam ** -2) / (p.loads() / p.A0) - 1.0)[:-1])        # the newest slice has not been loaded yet
    a = Parison(RD, GAP, Q, ViscoelasticLaw(ETA / 1e-4, 1e-4), RHO).extrude(3.0, 0.02)
    b = Parison(RD, GAP, Q, ViscoelasticLaw(0.0, 1.0, eta_s=ETA), RHO).extrude(3.0, 0.02)
    diff = np.max(np.abs(a.lam / b.lam - 1.0))
    note(f"elástico: equilibrio de cada rebanada {err:.1e}; Maxwell rápido frente a newtoniano {diff:.1e} (lambda hasta {b.lam.max():.4f})")
    assert err < 1e-10 and diff < 1e-3


# ----- programming and hand-over -----

def programmed():
    law = ViscoelasticLaw([3e3, 1e3], [0.1, 1.0], eta_s=200.0, alpha=0.2)
    gap = lambda t: 1.5e-3 + 1.0e-3 * t / 3.0                               # thicker at the top, the last to leave the die
    return Parison(0.015, gap, 4e-6, law, 750.0, swell=(1.05, 1.15)).extrude(3.0, 0.01)


def test_programming_and_hand_over():

    """A gap programmed from 1.5 to 2.5 mm over 3 s with swells 1.05 (radius) and 1.15 (thickness), a Giesekus melt of two modes: every slice
    left the die with 1.15 times the gap of its time; the volume is the extruded one; the membrane built on the hanging parison (equal lengths
    along the wall, the height from the arc length and the change of radius) has its thickness (at the slice centres) and its volume to the
    interpolation of the slices, below 1e-4 with 10, 20 and 40 elements; its Gauss points carry the conformation of their slices."""

    p = programmed()
    err_h0 = np.max(np.abs(p.h0 / (1.15 * (1.5e-3 + 1.0e-3 * p.born / 3.0)) - 1.0))
    errs = []
    for n in (10, 20, 40):
        m = p.to_membrane(n, 2)
        errs.append(abs(m.polymer_volume() / p.volume() - 1.0))
    h_m = np.interp(p.z(), m.X[:, 1], m.H)
    err_h = np.max(np.abs(h_m / p.thickness() - 1.0))
    c_ax = m.c[..., 0, 0, 0]
    note(f"espesor al salir {err_h0:.1e}; volumen de la membrana con 10, 20, 40 elementos: " + ", ".join(f"{e:.1e}" for e in errs)
         + f"; espesor en los centros {err_h:.1e}; conformación axial del modo rápido de {c_ax.min():.4f} a {c_ax.max():.4f}")
    assert err_h0 < 1e-12 and max(errs) < 1e-4 and err_h < 1e-2 and c_ax.max() > 1.0


def test_parison_blown_into_mold():

    """The programmed parison handed over (20 quadratic elements), held at the pinch (bottom) and at the blow pin (top), blown by 0.3 MPa
    reached in 50 ms into a cylinder of radius 40 mm: every free node ends on the wall and the wall material of the parison is kept."""

    p = programmed()
    m = p.to_membrane(20, 2)
    m.fix([0, m.n - 1])
    zb = m.X[0, 1]
    mold = MoldProfile([(m.X[0, 0], zb), (0.04, zb), (0.04, 0.0), (m.X[-1, 0], 0.0)])
    m.blow(0.5, 2e-3, pressure=lambda t: 3e5 * min(t / 0.05, 1.0), mold=mold)
    d, _ = mold.signed_distance(m.x[m.stuck])
    h = m.thickness()
    note(f"pegados {int(m.stuck.sum())} de {m.n} a t = {m.t * 1e3:.1f} ms; espesor de {h.min() * 1e3:.3f} a {h.max() * 1e3:.3f} mm; "
         f"material {m.polymer_volume() / m.polymer_volume(m.X) - 1:.1e}")
    assert m.stuck[1:-1].all() and np.max(np.abs(d)) < 1e-12 and abs(m.polymer_volume() / m.polymer_volume(m.X) - 1.0) < 1e-12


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
