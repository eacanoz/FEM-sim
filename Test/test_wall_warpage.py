"""Shrinkage and warpage of a blown part after the ejection (Source/Physics/WallWarpage.py, stage S6 of docs/PLAN_SOPLADO.md): the wall of an
axisymmetric membrane as a thin solid of hex27 with the contraction of every layer from its temperature at the ejection to room temperature.

Against exact solutions: a uniform temperature contracts the wall without stress (u = eps x); a temperature linear across the wall of a long
cylinder leaves, far from its ends, the bending fully restrained in both directions, sigma = E (eps_mean - eps(z)) / (1 - nu) (the classical
E alpha dT / (2 (1 - nu)) at the faces), and the mean radius contracts by the mean strain. Then the tube of Test/test_membrane.py, blown with the
heat through its wall and ejected after 4 s.

The rest of S6: the crystallinity of the wall (Nakamura in the columns of WallThermal, with its latent heat) against the isothermal law and the
energy balance; the recovery of the frozen orientation (anisotropic, volume-preserving) against the free strain of a uniformly oriented wall;
the stresses built up from the solidification of each layer (WallWarpage.history): with every layer solid from the start the history gives the
free solution whatever the mold did (linear elasticity does not remember the path), and a wall that solidifies layer by layer in the mold and
is ejected half-way against the 1D layered solution of the thin wall (plane stress, bending restrained: the in-plane strain is zero in the mold
and uniform after it). Last, a tube of the typical HDPE of Source/data/materials blown, cooled in the mold, ejected and cooled in air.

Run from the project root:  python -u Test/test_wall_warpage.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Physics.Membrane import AxisymmetricMembrane, MoldProfile, NeoHookean, ViscoelasticLaw, ViscoelasticMembrane, WallThermal, line_meridian
from Source.Physics.WallWarpage import WallWarpage, cool_in_air, record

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


def test_crystallization_in_the_wall_columns():

    """A column of WallThermal with the kinetics of the HDPE and no heat exchange (heat transfer coefficients of 1e-12): at 115 C without latent
    heat X = 1 - exp(-(K t)^n) exactly (tau = K t at a constant temperature); with the latent heat the column warms by latent X / cp
    (backward Euler conserves the energy, the source lagging one step)."""

    from Source.Material import material
    hdpe = material.from_file('PEAD_soplado')
    k = hdpe.kinetics
    T0 = 115.0
    adiabatic = dict(h_inside=1e-12, h_outside=1e-12, h_contact=1e-12)
    th = WallThermal(tube(), T0, 950.0, hdpe.Cp, hdpe.k, cells=4, kinetics=k, **adiabatic)
    dt, steps = 0.025, 40
    for _ in range(steps):
        th.step(dt)
    exact = 1.0 - np.exp(-(float(k.rate(T0)) * dt * steps) ** k.n)
    err_x = np.max(np.abs(th.X - exact))
    th2 = WallThermal(tube(), T0, 950.0, hdpe.Cp, hdpe.k, cells=4, kinetics=k, latent=hdpe.latent, **adiabatic)
    for _ in range(steps):
        th2.step(dt)
    err_e = np.max(np.abs(th2.T - T0 - hdpe.latent * th2.X / hdpe.Cp)) / (hdpe.latent / hdpe.Cp)
    note(f"X a {steps * dt:.0f} s: {th.X.mean():.3f} (exacta {exact:.3f}, error {err_x:.1e}); con calor latente sube {th2.T.mean() - T0:.1f} K, "
         f"balance {err_e:.1e}")
    assert err_x < 1e-12 and err_e < 1e-10 and 0.05 < exact < 0.99


def test_orientation_recovery_of_a_uniform_wall():

    """A wall with the same frozen conformation everywhere, stretched along the meridian (c = 4, 1/2, 1/2: meridian, hoop, thickness), and a
    recovery of 0.3: the strain -0.3 dev(ln c / 2) is the same in the hoop and normal directions, so it is compatible (u_r = eps_t r,
    u_z = eps_m z): the part takes it without stress, to round-off."""

    m = tube()
    nel, ng = len(m.conn), np.asarray(m.N).shape[0]
    c = np.broadcast_to(np.array([4.0, 0.5, 0.5]), (nel, ng, 1, 1, 3))
    w = WallWarpage(m, 4, np.pi / 2, 2, E, NU)
    w.set_temperature(25.0)
    w.set_orientation(0.3, conformation=c, G=[1.0])
    u = w.solve(lambda T: 0.0 * T)
    Lc = 0.5 * np.log([4.0, 0.5, 0.5])
    e_m, e_t = -0.3 * (Lc - Lc.mean())[:2]
    P = w.points()
    exact = np.column_stack([e_t * P[:, 0], e_t * P[:, 1], e_m * (P[:, 2] - P[w.anchor, 2])])
    err_u = np.max(np.abs(u - exact)) / abs(e_m * L)
    err_s = np.max(np.abs(w.stresses()[1])) / (E * abs(e_m))
    note(f"meridiano {e_m * 100:.2f} %, aro {e_t * 100:.2f} %: desplazamiento {err_u:.1e}, tensión {err_s:.1e}")
    assert err_u < 1e-8 and err_s < 1e-8


def _cooling(m, t_eject, times, cells=200):
    """Snapshots of a wall cooled from the mold side: T = 170 - 20 z - 60 t (1/2 + z), z = 0 inside to 1 at the mold; held until t_eject."""
    zc = (np.arange(cells) + 0.5) / cells
    T = lambda t, z: 170.0 - 20.0 * z - 60.0 * t * (0.5 + z)
    return T, [(t, np.repeat(T(t, zc)[None], m.n, 0), None, np.full(m.n, t < t_eject)) for t in times]


def test_history_with_every_layer_solid_is_the_free_solution():

    """Every layer solid from the start (T_solid above every temperature), held by the mold for half of the cooling and then released: the
    incremental solution ends where the free one of solve() does (the wall stress-free at the first snapshot), to round-off."""

    m = tube()
    _, snaps = _cooling(m, 0.5, np.linspace(0.0, 1.5, 7))
    shrink = lambda T: -1e-4 * (T - 25.0)
    w = WallWarpage(m, 4, np.pi / 2, 2, E, NU)
    w.history(snaps, shrink, T_solid=1e9)
    w0 = WallWarpage(m, 4, np.pi / 2, 2, E, NU)
    w0.set_temperature(snaps[0][1])
    w0.solve(shrink)
    err = np.max(np.abs(w.sigma - w0.sigma)) / np.max(np.abs(w0.sigma))
    note(f"tensiones frente a la solución libre {err:.1e} (hasta {np.max(np.abs(w0.sigma)) / 1e6:.1f} MPa)")
    assert err < 1e-8


def test_layers_solidifying_in_the_mold():

    """The tube of 20 mm and wall 1 mm cooled from the mold side (T = 170 - 20 z - 60 t (1/2 + z)), every layer solid below 120 C, held by
    the mold until 0.8 s (the outer half solid), then free, and cooled to 25 C. Against the 1D layered thin wall on the same Gauss points and
    weights (biaxial plane stress, bending restrained far from the ends; in the mold the in-plane strain is zero, after it uniform with no
    net force): the hoop and axial stresses in the middle of the length to 3 % of E alpha (T_solid - T_room) / (1 - nu) (the rest is of the
    order of h/R: the wall that shrinks in thickness on the mold moves its inner layers out), and the mean radius to 3 %."""

    m = tube()
    alpha, Ts, t_ej = 1e-4, 120.0, 0.8
    times = np.arange(0.0, 2.0001, 0.05)
    Tf, snaps = _cooling(m, t_ej, times)
    shrink = lambda T: -alpha * (T - 25.0)
    w = WallWarpage(m, 4, np.pi / 2, 4, E, NU)
    w.history(snaps, shrink, T_solid=Ts)
    S, xg = w.sigma, w.solid.disc.x_gp
    zg, th = xg[..., 2], np.arctan2(xg[..., 1], xg[..., 0])
    hoop = S[..., 0] * np.sin(th) ** 2 + S[..., 1] * np.cos(th) ** 2 - 2 * S[..., 3] * np.sin(th) * np.cos(th)
    sel = np.abs(zg - L / 2) < 0.006
    zeta, wt = w._gauss(w.zeta)[sel], w.solid.disc.detJw[sel]
    Ep = E / (1 - NU)
    mean = lambda a: np.sum(wt * a) / np.sum(wt)
    sig, solid, phi_n, eps = np.zeros_like(zeta), np.zeros_like(zeta, dtype=bool), None, 0.0
    for t, held in [(t, t < t_ej) for t in times] + [(None, False)]:
        T = np.full_like(zeta, 25.0) if t is None else Tf(t, zeta)
        phi, now = alpha * (T - 25.0), solid | (T < Ts)
        if phi_n is not None:
            de = np.where(solid, phi - phi_n, 0.0)
            Ee = np.where(now, Ep, Ep * w.E_melt)
            d = 0.0 if held else (mean(Ee * de) - mean(sig)) / mean(Ee)
            sig, eps = sig + Ee * (d - de), eps + d
        solid, phi_n = now, phi
    scale = Ep * alpha * (Ts - 25.0)
    err_h = np.max(np.abs(hoop[sel] - sig)) / scale
    err_a = np.max(np.abs(S[..., 2][sel] - sig)) / scale
    ur, _ = w.midsurface()
    err_r = abs(ur[len(ur) // 2] / R0 / eps - 1)
    note(f"tensión de aro {err_h:.1e} y axial {err_a:.1e} de {scale / 1e6:.1f} MPa (la capa interior a {sig[np.argmin(zeta)] / 1e6:.1f} MPa, "
         f"la exterior a {sig[np.argmax(zeta)] / 1e6:.1f}); radio {err_r:.1e}")
    assert err_h < 3e-2 and err_a < 3e-2 and err_r < 3e-2


def test_hdpe_tube_blown_cooled_and_ejected():

    """The tube of test_blown_tube_ejected with the typical HDPE (its Tait pvT with the crystallinity of the Nakamura kinetics in the wall and
    its latent heat): blown, 3 s in the mold at 20 C, ejected and 20 s in air. The stresses from the solidification of every layer (a
    relative crystallinity above 0.3) with the mold holding the stuck and the clamped nodes, then the recovery of 5 % of the frozen
    orientation. The wall crystallizes on the mold; the part stays symmetric; the side wall shrinks by a few per cent (the order of an HDPE
    bottle; these are typical data, not a grade); the hoop orientation of the blow adds hoop shrinkage and leaves the axial one."""

    from Source.Material import material
    from Source.Physics.Rheology import arrhenius_shift
    hdpe = material.from_file('PEAD_soplado')
    Rt, Lt, Ht, Rm = 0.01, 0.1, 2e-3, 0.025
    R, Z, conn = line_meridian((Rt, 0.0), (Rt, Lt), 20, 2)
    law = ViscoelasticLaw([8e4, 2e4], [0.1, 1.0], 1e3, shift=arrhenius_shift(3000.0, 200.0), T_noflow=hdpe.T_noflow)
    m = ViscoelasticMembrane(R, Z, conn, Ht, law, layers=6)
    m.fix([0, len(R) - 1])
    th = WallThermal(m, 200.0, 900.0, hdpe.Cp, hdpe.k, cells=6, h_inside=20.0, T_inside=25.0, h_outside=10.0, T_outside=25.0, h_contact=2000.0,
                     T_mold=20.0, kinetics=hdpe.kinetics, latent=hdpe.latent)
    snaps = []

    def keep(mb):
        if not snaps or mb.t - snaps[-1][0] >= 0.1 - 1e-9:
            snaps.append(record(mb, th))

    m.blow(3.0, 2e-3, pressure=lambda t: 2e5 * min(t / 0.05, 1.0), mold=MoldProfile([(Rt, 0.0), (Rm, 0.0), (Rm, Lt), (Rt, Lt)]), thermal=th,
           on_step=keep)
    X_eject = th.X.copy()
    snaps += cool_in_air(th, 20.0, 0.05, every=40, t0=m.t)
    note(f"{len(snaps)} instantáneas; cristalinidad al expulsar {X_eject.min():.2f} a {X_eject.max():.2f}, a los 20 s {th.X.min():.2f}")
    x = np.asarray(m.x)
    wall = np.flatnonzero(m.stuck & (x[:, 0] > Rm - 1e-4))                    # the side wall on the mold
    a0, a1 = wall.min(), wall.max()
    results = {}
    for name, recovery in (('sin orientación', 0.0), ('con el 5 % de la orientación', 0.05)):
        w = WallWarpage(m, 4, np.pi / 2, 3, 1e9, 0.4)
        w.set_orientation(recovery)
        u = w.history(snaps, hdpe.pvt, T_solid=hdpe.T_noflow, X_solid=0.3)
        ur, uz = w.midsurface()
        a, b = (w.j == 0), (w.j == w.j.max())
        sym = np.max(np.abs(np.sort(u[a, 0]) - np.sort(u[b, 1]))) / np.max(np.abs(u))
        hoop = -np.median(ur[wall] / x[wall, 0])
        axial = -(uz[a1] - uz[a0]) / (x[a1, 1] - x[a0, 1])
        vm = w.stresses()[1]
        results[name] = (hoop, axial, sym, vm.max(), np.abs(u).max())
        note(f"{name}: contracción de aro {hoop * 100:.2f} %, axial {axial * 100:.2f} % en la pared lateral; simetría {sym:.1e}; "
             f"von Mises hasta {vm.max() / 1e6:.1f} MPa; desplazamiento hasta {np.abs(u).max() * 1e3:.2f} mm")
    (h0, a0_, s0, v0, u0), (h1, a1_, s1, v1, u1) = results.values()
    assert X_eject.max() > 0.5 and np.all(th.X >= X_eject - 1e-12)
    assert max(s0, s1) < 1e-8 and np.all(np.isfinite([v0, v1])) and max(u0, u1) < 0.2 * Rm
    assert 0.01 < h0 < 0.06 and 0.01 < a0_ < 0.06 and h1 > h0 and abs(a1_ - a0_) < h1 - h0


def _law3d():
    return ViscoelasticLaw([1e5], [1.0])


def _sheet(nu_=6, nv_=4):
    """A flat Membrane3D of 6-node triangles off every coordinate plane (no symmetry: the six rigid modes held by multipliers)."""
    from Source.Physics.Membrane3D import Membrane3D
    from Source.Pre_processing.MembraneMesh import _grid_triangles
    s, t = np.meshgrid(np.linspace(0, 1, 2 * nu_ + 1), np.linspace(0, 1, 2 * nv_ + 1), indexing='ij')
    X = np.column_stack([0.01 + 0.06 * s.ravel(), 0.02 + 0.04 * t.ravel(), np.full(s.size, 0.1)])
    return Membrane3D(X, _grid_triangles(nu_, nv_, 2), 1e-3, _law3d(), sign=1.0)


def test_3d_wall_uniform_shrinkage_of_a_sphere_octant():

    """The wall of an octant of sphere (Membrane3D, 6-node triangles, radius 50 mm, 1 mm) as wedges of three tet10, the planes x, y, z = 0
    found on the mesh: a uniform contraction moves every point by eps x without stress, to round-off (the nodes on a plane keep their
    normal in it, so the wall stays on the plane)."""

    from Source.Physics.Membrane3D import Membrane3D
    from Source.Physics.WallWarpage import WallWarpage3D
    from Source.Pre_processing.MembraneMesh import octant_sphere
    X, T = octant_sphere(0.05, 6, 2)
    w = WallWarpage3D(Membrane3D(X, T, 1e-3, _law3d()), 2, E, NU)
    w.set_temperature(100.0)
    u = w.solve(lambda T: -1e-4 * (T - 25.0))
    e = -7.5e-3
    err_u = np.max(np.abs(u - e * w.points())) / abs(e * 0.05)
    err_s = np.max(np.abs(w.sigma)) / (E * abs(e))
    note(f"planos {w.symmetry_planes}, {w.solid.nel} tet10: desplazamiento {err_u:.1e}, tensión {err_s:.1e}")
    assert w.symmetry_planes == ('x', 'y', 'z') and err_u < 1e-8 and err_s < 1e-8


def test_3d_wall_orientation_of_a_flat_sheet():

    """A flat sheet with its melt stretched along a direction at 30 degrees (c = 4, 1/2, 1/2 along it, across it in the plane and across
    the thickness), recovery 0.3: the pushed-forward conformation gives the strain -0.3 dev(ln c / 2) in that frame, uniform and so free
    of stress; the strain of the solid is that tensor (shears included) to round-off, with no plane of symmetry (the six rigid modes held
    by Lagrange multipliers). Then the same sheet held by the mold on its outer face for part of a cooling and released: the history ends
    on the free solution (to round-off of E alpha (T - T_room))."""

    from Source.Physics.WallWarpage import WallWarpage3D
    m = _sheet()
    nel, ng = len(m.conn), m.N.shape[0]
    d = np.array([np.cos(np.pi / 6), np.sin(np.pi / 6), 0.0])
    m.set_conformation(np.broadcast_to(np.array([4.0, 0.5, 0.5]), (nel, ng, 1, 1, 3)), np.broadcast_to(d, (nel, ng, 3)))
    w = WallWarpage3D(m, 2, E, NU)
    w.set_temperature(25.0)
    w.set_orientation(0.3)
    w.solve(lambda T: 0.0 * T)
    Lc = 0.5 * np.log([4.0, 0.5, 0.5])
    dv = -0.3 * (Lc - Lc.mean())
    d2, nz = np.array([-d[1], d[0], 0.0]), np.array([0.0, 0.0, 1.0])
    Et = dv[0] * np.outer(d, d) + dv[1] * np.outer(d2, d2) + dv[2] * np.outer(nz, nz)
    ev = np.array([Et[0, 0], Et[1, 1], Et[2, 2], 2 * Et[0, 1], 2 * Et[0, 2], 2 * Et[1, 2]])
    err_e = np.max(np.abs(w.solid.strain() - ev)) / np.max(np.abs(ev))
    err_s = np.max(np.abs(w.sigma)) / (E * np.max(np.abs(ev)))
    zc = (np.arange(20) + 0.5) / 20
    snaps = [(t, np.repeat((170.0 - 20.0 * zc - 60.0 * t * (0.5 + zc))[None], m.n, 0), None, np.full(m.n, t < 0.5)) for t in (0.0, 0.4, 0.8, 1.2)]
    shrink = lambda T: -1e-4 * (T - 25.0)
    wh = WallWarpage3D(m, 2, E, NU)
    wh.history(snaps, shrink, T_solid=1e9)
    w0 = WallWarpage3D(m, 2, E, NU)
    w0.set_temperature(snaps[0][1])
    w0.solve(shrink)
    err_h = np.max(np.abs(wh.sigma - w0.sigma)) / (E * 1e-4 * 145.0)                # (a free plate bends with a linear profile: little stress)
    note(f"deformación {err_e:.1e}, tensión {err_s:.1e}; la historia sujeta y soltada frente a la libre {err_h:.1e}")
    assert err_e < 1e-8 and err_s < 1e-8 and err_h < 1e-8


def test_3d_wall_of_a_cylinder_equals_the_axisymmetric_one():

    """The long cylinder of test_gradient_across_a_long_cylinder revolved over a quarter as a Membrane3D and its wall in tet10 (4 wedges across):
    the mean radius in the middle equals that of the axisymmetric hex27 wall to 1e-3 (and is the same around the quarter to 1 %), and the hoop
    and axial stresses are E (eps_mean - eps(z)) / (1 - nu) to 2.5 % of E alpha dT / (2 (1 - nu))."""

    from Source.Physics.Membrane3D import Membrane3D
    from Source.Physics.WallWarpage import WallWarpage3D
    from Source.Pre_processing.MembraneMesh import revolve
    R, Z, conn = line_meridian((R0, 0.0), (R0, L), 20, 2)
    Xc, Tc = revolve(R, Z, 4, 2, 0.0, np.pi / 2)
    mc = Membrane3D(Xc, Tc, H, _law3d())
    w3 = WallWarpage3D(mc, 4, E, NU)
    cells, alpha = 1000, 1e-4
    Tl = np.linspace(100.0, 60.0, cells)
    shrink = lambda t: -alpha * (t - 25.0)
    w3.set_temperature(np.repeat(Tl[None], mc.n, axis=0))
    w3.solve(shrink)
    ma = tube()
    wa = WallWarpage(ma, 4, np.pi / 2, 4, E, NU)
    wa.set_temperature(np.repeat(Tl[None], ma.n, axis=0))
    wa.solve(shrink)
    um, x = w3.midsurface(), np.asarray(mc.x)
    mid = np.flatnonzero(np.isclose(x[:, 2], L / 2))
    ur3 = np.sum(um[mid, :2] * x[mid, :2], 1) / np.hypot(x[mid, 0], x[mid, 1])
    ura, _ = wa.midsurface()
    err_r, spread = abs(ur3.mean() / ura[len(ura) // 2] - 1), ur3.std() / abs(ur3.mean())
    S, xg = w3.sigma, w3.solid.disc.x_gp
    zg, th = xg[..., 2], np.arctan2(xg[..., 1], xg[..., 0])
    hoop = S[..., 0] * np.sin(th) ** 2 + S[..., 1] * np.cos(th) ** 2 - 2 * S[..., 3] * np.sin(th) * np.cos(th)
    sel = np.abs(zg - L / 2) < 0.006
    eps = shrink(np.interp(w3._gauss(w3.zeta), (np.arange(cells) + 0.5) / cells, Tl))
    exact = E / (1 - NU) * (shrink(Tl.mean()) - eps)
    ref = E * alpha * 40.0 / (2 * (1 - NU))
    err_h = np.max(np.abs(hoop[sel] - exact[sel])) / ref
    err_a = np.max(np.abs(S[..., 2][sel] - exact[sel])) / ref
    note(f"{w3.solid.nel} tet10: radio frente al axisimétrico {err_r:.1e} (dispersión alrededor {spread:.1e}); aro {err_h:.1e}, axial {err_a:.1e}")
    assert err_r < 1e-3 and spread < 1e-2 and err_h < 2.5e-2 and err_a < 2.5e-2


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
