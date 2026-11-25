"""Axisymmetric membrane (Source/Physics/Membrane.py), stages S1 to S3 of docs/PLAN_SOPLADO.md.

S1, the inflation driven by the volume, against exact solutions: a tube held in z (plane strain, p R0 / (mu H) = 1 - l^-4) to round-off; the
neo-Hookean sphere (p R0 / (mu H) = 2 (l^-1 - l^-7)) through its pressure maximum at l = 7^(1/6), with the convergence order of linear and quadratic
elements; the Mooney-Rivlin sphere through its maximum and minimum; the local equilibrium of the sphere (Laplace) and the wall material.

S2, the mold with sticking contact: the signed distance to a polyline; the relaxed energy of TensionField; a sheet in plane strain blown into a box
against the exact sticking solution (in plane strain the free part is a circular arc of uniform stretch, so the geometric model of thermoforming is
exact); a sphere blown into a concentric sphere; a sphere blown into a cylinder (first contact at the equator, thickness at the poles converging
with the mesh, the order of the contacts independent of the volume step).

S3, the viscoelastic melt in time: the sphere of Maxwell and Giesekus melt against its ODE (first order in time); the elastic limit equal to the
neo-Hookean wall; the gas of the blow line against the ODE with the amount of gas; the column of heat through the wall against a fine method of
lines and its energy balance; the tube held at both ends (which the hyperelastic wall cannot follow) blown to the end, with and without heat.

Run from the project root:  python -u Test/test_membrane.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scipy.integrate import quad, solve_ivp

from Source.Physics.Membrane import (R_GAS, AxisymmetricMembrane, GasSupply, MoldProfile, MooneyRivlin, NeoHookean, TensionField,
                                     ViscoelasticLaw, ViscoelasticMembrane, WallThermal, arc_meridian, line_meridian)

START = time.perf_counter()
MU, H, R0 = 1.0e6, 1.0e-3, 0.02                                        # Pa, m, m: a melt-like modulus and a parison of 1 mm on a radius of 20 mm


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def sphere(n, order, law):

    """A closed sphere of radius R0: the meridian from the south pole to the north pole, both held on the axis, the south pole held in z."""

    R, Z, conn = arc_meridian(R0, 0.0, np.pi, n, order)
    m = AxisymmetricMembrane(R, Z, conn, H, law)
    m.fix([0, len(R) - 1], 0, 0.0)
    m.fix(0, 1)
    return m


def neo_hookean_sphere(lam):
    return 2.0 * MU * H / R0 * (1.0 / lam - lam ** -7)


def test_tube_plane_strain():

    """A tube of radius R0 with every node held in z (lambda_z = 1): it stays a cylinder, h = H / lambda and p = mu H / R0 (1 - lambda^-4),
    to round-off with linear and quadratic elements, from lambda = 1.1 to 4."""

    out = []
    for order in (1, 2):
        R, Z, conn = line_meridian((R0, 0.0), (R0, 2 * R0), 6, order)
        m = AxisymmetricMembrane(R, Z, conn, H, NeoHookean(MU))
        m.fix(np.arange(len(R)), 1)
        lam = np.linspace(1.1, 4.0, 15)
        p = m.inflate(m.V0 * lam ** 2)
        exact = MU * H / R0 * (1.0 - lam ** -4)
        err_p = np.max(np.abs(p / exact - 1.0))
        err_r = np.max(np.abs(m.x[:, 0] / (lam[-1] * R0) - 1.0))
        err_h = np.max(np.abs(m.thickness() * lam[-1] / H - 1.0))
        out.append((order, err_p, err_r, err_h))
        assert err_p < 1e-10 and err_r < 1e-12 and err_h < 1e-12
    note("; ".join(f"orden {o}: p {a:.1e}, r {b:.1e}, h {c:.1e}" for o, a, b, c in out))


def test_sphere_neo_hookean_convergence():

    """The neo-Hookean sphere inflated by volume from lambda = 1.05 to 3 (through the maximum at 1.383): largest error of p over the curve against
    2 mu H / R0 (l^-1 - l^-7), lambda = (V / V0)^(1/3); it falls with order 2 for linear and 4 for quadratic elements (8, 16, 32 elements)."""

    lam = np.linspace(1.05, 3.0, 40)
    exact = neo_hookean_sphere(lam)
    rows = []
    for order in (1, 2):
        errors = []
        for n in (8, 16, 32):
            m = sphere(n, order, NeoHookean(MU))
            p = m.inflate(m.V0 * lam ** 3)
            errors.append(np.max(np.abs(p / exact - 1.0)))
            assert max(m.iterations) <= 10
        rate = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
        rows.append((order, errors, rate))
        assert rate.min() > (1.9 if order == 1 else 3.7)
    assert rows[0][1][-1] < 2e-3 and rows[1][1][-1] < 2e-7
    note("; ".join(f"orden {o}: " + ", ".join(f"{e:.2e}" for e in errs) + f" (órdenes {', '.join(f'{r:.2f}' for r in rate)})" for o, errs, rate in rows))


def test_sphere_pressure_maximum():

    """The pressure maximum of the neo-Hookean sphere: a parabola through the three samples around the largest pressure (quadratic elements, 16)
    puts it at lambda = 7^(1/6) = 1.38309 and p R0 / (mu H) = 1.2394 (exact values)."""

    m = sphere(16, 2, NeoHookean(MU))
    lam = np.linspace(1.30, 1.46, 33)
    p = m.inflate(m.V0 * lam ** 3) * R0 / (MU * H)
    k = int(np.argmax(p))
    a, b, c = np.polyfit(lam[k - 1:k + 2], p[k - 1:k + 2], 2)
    lam_max, p_max = -b / (2 * a), c - b * b / (4 * a)
    exact_lam = 7.0 ** (1.0 / 6.0)
    exact_p = 2.0 * (1.0 / exact_lam - exact_lam ** -7)
    note(f"máximo en lambda = {lam_max:.5f} (exacto {exact_lam:.5f}), p R0 / (mu H) = {p_max:.5f} (exacto {exact_p:.5f})")
    assert abs(lam_max - exact_lam) < 1e-3 and abs(p_max / exact_p - 1.0) < 1e-5


def test_sphere_mooney_rivlin():

    """Mooney-Rivlin sphere, C2 / C1 = 0.1: p = 4 H / R0 (C1 (l^-1 - l^-7) + C2 (l - l^-5)) has a maximum and a minimum before it rises again;
    the volume drive follows it from lambda = 1.05 to 6 (quadratic elements, 16)."""

    C1, C2 = 0.5 * MU, 0.05 * MU
    m = sphere(16, 2, MooneyRivlin(C1, C2))
    lam = np.linspace(1.05, 6.0, 60)
    p = m.inflate(m.V0 * lam ** 3)
    exact = 4.0 * H / R0 * (C1 * (1.0 / lam - lam ** -7) + C2 * (lam - lam ** -5))
    err = np.max(np.abs(p / exact - 1.0))
    k_max = int(np.argmax(exact[:30]))
    k_min = k_max + int(np.argmin(exact[k_max:]))
    note(f"error de p {err:.1e}; máximo cerca de lambda = {lam[k_max]:.2f}, mínimo cerca de {lam[k_min]:.2f}; iteraciones de Newton <= {max(m.iterations)}")
    assert 0 < k_max < k_min < len(lam) - 1 and err < 1e-5


def test_sphere_equilibrium_and_material():

    """At lambda = 3 on the sphere (quadratic, 16): the hoop and meridian stresses are equal and satisfy Laplace, sigma = p a / (2 h) (a the radius of the sphere), at the Gauss
    points and the thickness is H / lambda^2, to the error of the mesh (1e-5); the volume of wall material is that of the reference to round-off."""

    m = sphere(16, 2, NeoHookean(MU))
    lam = 3.0
    m.inflate(m.V0 * np.linspace(1.1, lam, 12) ** 3)
    s1, s2 = m.stresses()
    l1, l2, l3 = m.stretches()
    X = m.x[m.conn]
    centre = 0.5 * (m.x[0, 1] + m.x[-1, 1])
    a = np.hypot(np.einsum('gk,ek->eg', m.N, X[..., 0]), np.einsum('gk,ek->eg', m.N, X[..., 1]) - centre)     # radius of the sphere
    laplace = m.p * a / (2.0 * H * l3)
    err_l = np.max(np.abs(s2 / laplace - 1.0))
    err_s = np.max(np.abs(s1 / s2 - 1.0))
    err_h = np.max(np.abs(m.thickness() * lam ** 2 / H - 1.0))
    err_m = abs(m.polymer_volume() / m.polymer_volume(m.X) - 1.0)
    note(f"Laplace {err_l:.1e}, sigma_1 / sigma_2 {err_s:.1e}, espesor {err_h:.1e} (polos incluidos), material {err_m:.1e}")
    assert err_l < 5e-5 and err_s < 5e-5 and err_h < 5e-5 and err_m < 1e-12


# ----- S2: the mold -----

def test_mold_profile_signed_distance():

    """The signed distance to the polyline of a box (cavity on the left): inside, outside past a side, outside past a corner (the mean normal of
    the vertex) and on the wall; the closest points."""

    mold = MoldProfile([(0.0, 0.0), (2.0, 0.0), (2.0, 3.0), (0.0, 3.0)])
    x = np.array([[1.0, 1.0], [2.5, 1.0], [2.3, -0.4], [2.0, 2.0], [1.0, -0.1]])
    d, c = mold.signed_distance(x)
    exact_d = np.array([1.0, -0.5, -0.5, 0.0, -0.1])
    exact_c = np.array([[1.0, 0.0], [2.0, 1.0], [2.0, 0.0], [2.0, 2.0], [1.0, 0.0]])
    note(f"distancias {np.round(d, 12)}")
    assert np.max(np.abs(d - exact_d)) < 1e-12 and np.max(np.abs(c - exact_c)) < 1e-12


def test_tension_field():

    """The relaxed energy of TensionField: equal to the law where both tensions are positive, the uniaxial energy where one direction wrinkles
    (no stress across the wrinkles, continuous at the boundary), zero where both are slack (plus the residual fraction); a tube held in z and
    deflated (hoop and meridian slack) pulls with residual times the neo-Hookean pressure."""

    import jax
    law = NeoHookean(MU)
    tf = TensionField(law, residual=0.0)
    l2 = 1.44
    nat = l2 ** -0.5                                                     # natural width of the uniaxial state in direction 2
    W_taut = float(tf.W(1.1, l2))
    W_wr = float(tf.W(0.7, l2))
    W_edge = float(law.W(nat, l2))
    W_slack = float(tf.W(0.9, 0.95))
    s1 = 0.7 * float(jax.grad(tf.W, argnums=0)(0.7, l2))                 # stress across the wrinkles
    s1_edge = nat * float(jax.grad(law.W, argnums=0)(nat, l2))           # the unrelaxed one at the boundary: zero
    assert abs(W_taut / float(law.W(1.1, l2)) - 1.0) < 1e-14 and abs(W_wr / W_edge - 1.0) < 1e-14
    assert W_slack == 0.0 and s1 == 0.0 and abs(s1_edge) < 1e-9 * MU
    R, Z, conn = line_meridian((R0, 0.0), (R0, 2 * R0), 6, 1)
    out = []
    for residual in (1e-4, 1e-2):
        m = AxisymmetricMembrane(R, Z, conn, H, TensionField(law, residual))
        m.fix(np.arange(len(R)), 1)
        lam = np.array([0.95, 0.9, 0.8])
        p = m.inflate(m.V0 * lam ** 2)
        ratio = p / (MU * H / R0 * (1.0 - lam ** -4))
        out.append(ratio)
        assert np.max(np.abs(ratio / residual - 1.0)) < 1e-9
    note(f"tubo desinflado: p / p_neo-Hookeano = {out[0][0]:.3e} (residuo 1e-4), {out[1][0]:.3e} (1e-2)")


W_BOX, D_BOX = 0.1, 0.025                                              # a sheet of width W clamped at the rim of a box of depth D < W / 2


def box_reference():

    """The exact thickness of the sheet stuck on the bottom (as a function of the distance z from the side wall) and on the side wall (of the
    depth x). In plane strain the free part has a uniform tension, so a uniform stretch, and is a circular arc. Free: the arc through the two
    clamps. Phase 1: the arc from the clamp tangent to the bottom at z_c, radius rho = (z_c^2 + D^2) / (2D), length L = rho arccos(1 - D/rho),
    from z_c = W/2 down to D. Phase 2: the arc tangent to the bottom at z = rho and to the side at x = D - rho, length pi rho / 2. The material
    that sticks at a front moving by dz has the reference length dz / lambda, lambda = L / S (S the free reference length of a half):
    dS/dz_c = S / L, and the thickness stuck there is H S / L."""

    half, D = W_BOX / 2, D_BOX

    def L1(z):
        rho = (z * z + D * D) / (2 * D)
        return rho * np.arccos(1.0 - D / rho)

    def S1(z):
        return half * np.exp(-quad(lambda s: 1.0 / L1(s), z, half, epsabs=0, epsrel=1e-12)[0])

    SD = S1(D)

    def S2(rho):
        return SD * (rho / D) ** (4.0 / np.pi)

    def bottom(z):
        return H * S1(z) / L1(z) if z >= D else H * S2(z) / (np.pi * z / 2)

    def side(x):
        rho = D - x
        return H * S2(rho) / (np.pi * rho / 2)

    rho0 = (D * D + half * half) / (2 * D)
    lam0 = rho0 * np.arcsin(half / rho0) / half                         # stretch of the free arc when it reaches the bottom
    p0 = MU * H * (lam0 - lam0 ** -3) / rho0                            # T / rho, T = mu H (lambda - lambda^-3) in plane strain
    return bottom, side, p0


def blow_box(n, order=1, dV_fraction=1 / 20):
    R, Z, conn = line_meridian((0.0, 0.0), (0.0, W_BOX), n, order)
    m = AxisymmetricMembrane(R, Z, conn, H, NeoHookean(MU), plane=True, sign=1)
    m.fix([0, len(R) - 1])
    a0 = 0.002                                                          # a flat sheet has no stiffness across it: start from a shallow bulge
    m.x[:, 0] = 4 * a0 * m.X[:, 1] * (W_BOX - m.X[:, 1]) / W_BOX ** 2
    m.solve_volume(m.volume())
    mold = MoldProfile([(0.0, 0.0), (D_BOX, 0.0), (D_BOX, W_BOX), (0.0, W_BOX)])
    rho_end = 0.1 * D_BOX
    history = m.inflate_into(mold, W_BOX * D_BOX - 2 * rho_end ** 2 * (1 - np.pi / 4), dV=dV_fraction * W_BOX * D_BOX)
    return m, mold, history


def test_sheet_into_box_plane_strain():

    """Sheet 100 mm wide, 1 mm thick, blown in plane strain into a box 25 mm deep until the free corners have a radius of 2.5 mm: the pressure
    at the first contact and the thickness of every stuck node against the exact sticking solution. Away from the corners (on the bottom farther
    than D/2 from the side, on the side less than D/2 deep) the largest error falls with the mesh (32, 64, 128 linear elements); in the corners
    the thickness goes to zero as rho^(1 - 4/pi) and the error is larger. With a volume step 3 times larger the result is the same (the
    contacts are located, not stepped over)."""

    bottom, side, p0 = box_reference()
    rows = []
    for n in (32, 64, 128):
        m, mold, (V, P, C) = blow_box(n)
        p_first = P[np.argmax(C > 0)]
        s = np.flatnonzero(m.stuck)
        x, h = m.x[s], m.thickness()[s]
        on_bottom = np.abs(x[:, 0] - D_BOX) < 1e-9
        z = np.minimum(x[:, 1], W_BOX - x[:, 1])
        exact = np.array([bottom(zz) if b else side(xx) for zz, b, xx in zip(z, on_bottom, x[:, 0])])
        err = np.abs(h / exact - 1.0)
        far = (on_bottom & (z > 0.5 * D_BOX)) | (~on_bottom & (x[:, 0] < 0.5 * D_BOX))
        d, _ = mold.signed_distance(m.x[m.stuck])
        rows.append((n, abs(p_first / p0 - 1.0), err[far].max(), np.median(err), err.max()))
        assert np.max(np.abs(d)) < 1e-12 and abs(m.polymer_volume() / m.polymer_volume(m.X) - 1.0) < 1e-12
    for n, ep, ef, em, ea in rows:
        note(f"{n} elementos: p del primer contacto {ep:.1e}; espesor lejos de las esquinas {ef:.2e}, mediana {em:.2e}, con las esquinas {ea:.2e}")
    far_err = [r[2] for r in rows]
    assert far_err[0] > far_err[1] > far_err[2] and far_err[2] < 2e-3 and rows[2][1] < 1e-3
    a, _, _ = blow_box(64)
    b, _, _ = blow_box(64, dV_fraction=3 / 20)
    diff = np.max(np.abs(a.thickness() - b.thickness())) / H
    note(f"paso de volumen 3 veces mayor: espesor igual a {diff:.1e} H")
    assert diff < 1e-6


def sphere_centred(n, order, law):

    """The sphere of radius R0 with its centre held at the origin: both poles on the axis, the equator (the middle node) held in z."""

    R, Z, conn = arc_meridian(R0, 0.0, np.pi, n, order)
    m = AxisymmetricMembrane(R, Z, conn, H, law)
    m.fix([0, len(R) - 1], 0, 0.0)
    m.fix((len(R) - 1) // 2, 1)
    return m


def test_sphere_into_sphere():

    """A sphere blown into a concentric spherical mold of radius 2.5 R0 (a polygon of 4000 sides): every node touches it within a change of
    volume of 1e-5 (the discrete sphere is round to 1e-6), the first at the pressure of the free sphere at lambda = 2.5, and stays with
    h = H / lambda^2 (quadratic elements, 16)."""

    Rm = 2.5 * R0
    t = np.linspace(0.0, np.pi, 4001)
    mold = MoldProfile(np.column_stack([Rm * np.sin(t), -Rm * np.cos(t)]))
    m = sphere_centred(16, 2, NeoHookean(MU))
    V, P, C = m.inflate_into(mold, 1.01 * 4.0 / 3.0 * np.pi * Rm ** 3, dV=2.0 * m.V0)
    lam = Rm / R0
    err_p = abs(P[np.argmax(C > 0)] / neo_hookean_sphere(lam) - 1.0)
    err_h = np.max(np.abs(m.thickness() * lam ** 2 / H - 1.0))
    spread = np.ptp(m.stuck_volume) / np.min(m.stuck_volume)
    note(f"pegados {int(m.stuck.sum())} de {m.n} con volúmenes de contacto dentro de {spread:.1e}; p del primer contacto {err_p:.1e}, espesor {err_h:.1e}")
    assert m.stuck.all() and spread < 1e-5 and err_p < 1e-5 and err_h < 1e-5


def test_sphere_into_cylinder():

    """A sphere of radius R0 = 20 mm blown into a cylinder of radius 40 mm and height 100 mm (TensionField over neo-Hookean, quadratic elements) up to
    98 % of its volume: the equator touches first, as a free sphere at lambda = 2 (h = H / 4); the contact spreads over the side, the poles touch
    the ends and the corners are last. The nodal thickness at the equator (the mean of its two elements, which go on stretching after the node
    sticks) tends to H / 4 with the mesh, and the thickness at the poles converges with the mesh (16, 32, 64 elements, order about 2); the stuck nodes
    are on the wall, the wall material is kept, and a smaller volume step gives the same thickness."""

    Rc, Hc = 2.0 * R0, 2.5 * R0
    mold = MoldProfile([(0.0, -Hc), (Rc, -Hc), (Rc, Hc), (0.0, Hc)])
    Vc = np.pi * Rc ** 2 * 2 * Hc
    poles, equator = [], []
    for n in (16, 32, 64):
        m = sphere_centred(n, 2, TensionField(NeoHookean(MU)))
        m.inflate_into(mold, 0.98 * Vc, dV=0.1 * Vc)
        mid = (m.n - 1) // 2
        first = np.flatnonzero(m.stuck_volume == np.nanmin(m.stuck_volume))
        h = m.thickness()
        d, _ = mold.signed_distance(m.x[m.stuck])
        poles.append(h[0] / H)
        equator.append(abs(h[mid] * 4.0 / H - 1.0))
        assert mid in first
        assert np.max(np.abs(d)) < 1e-12 and abs(m.polymer_volume() / m.polymer_volume(m.X) - 1.0) < 1e-12
    rate = np.log2((poles[0] - poles[1]) / (poles[1] - poles[2]))
    m1 = sphere_centred(32, 2, TensionField(NeoHookean(MU)))
    m1.inflate_into(mold, 0.98 * Vc, dV=0.1 * Vc)
    m2 = sphere_centred(32, 2, TensionField(NeoHookean(MU)))
    m2.inflate_into(mold, 0.98 * Vc, dV=0.03 * Vc)
    diff = np.max(np.abs(m1.thickness() - m2.thickness())) / H
    note(f"ecuador (primer contacto) frente a H/4: {equator[0]:.1e}, {equator[1]:.1e}, {equator[2]:.1e}; polos h/H = {poles[0]:.6f}, {poles[1]:.6f}, {poles[2]:.6f} (orden {rate:.2f}); "
         f"paso de volumen 0.1 frente a 0.03: {diff:.1e} H")
    assert equator[0] > equator[1] > equator[2] and equator[2] < 1e-3 and 1.5 < rate < 2.6 and diff < 1e-6


# ----- S3: viscoelastic wall, time, gas and heat -----

G_VE, LAM_VE, ETA_VE = 1e5, 1.0, 1e4                                  # one mode and a solvent (beta = 0.09); elastic pressure maximum 1.24 G H / R0 = 6.2 kPa


def ve_sphere(n, order, law, layers=1):
    R, Z, conn = arc_meridian(R0, 0.0, np.pi, n, order)
    m = ViscoelasticMembrane(R, Z, conn, H, law, layers=layers)
    m.fix([0, len(R) - 1], 0, 0.0)
    m.fix((len(R) - 1) // 2, 1)
    return m


def sphere_ode(p_of_y, t_end, alpha, t_eval, extra=None):

    """The viscoelastic sphere as an ODE in (lambda, c, c3[, N]): equibiaxial c1 = c2 = c, D = lambda_dot / lambda, D3 = -2 D, and the wall
    equilibrium p R0 lambda^3 / (2H) = G (c - c3) + 6 eta_s D solved for D; p = p_of_y(t, y). extra(t, y, D) gives the rates of the extra
    unknowns."""

    def rhs(t, y):
        lam, c, c3 = y[:3]
        D = (p_of_y(t, y) * R0 * lam ** 3 / (2 * H) - G_VE * (c - c3)) / (6 * ETA_VE)
        out = [D * lam, 2 * D * c - ((c - 1) + alpha * (c - 1) ** 2) / LAM_VE, -4 * D * c3 - ((c3 - 1) + alpha * (c3 - 1) ** 2) / LAM_VE]
        return out + ([] if extra is None else extra(t, y, D))

    y0 = [1.0, 1.0, 1.0] + ([] if extra is None else [extra.y0])
    return solve_ivp(rhs, (0.0, t_end), y0, rtol=1e-11, atol=1e-13, t_eval=t_eval, method='Radau')


def test_viscoelastic_sphere_against_ode():

    """A sphere of upper-convected Maxwell (alpha = 0) and of Giesekus (alpha = 0.3) melt with a solvent, blown by a pressure that rises to 4 kPa
    in 0.2 s (below the elastic maximum) and then held: lambda(t) at 0.5, 1, 1.5 and 2 s against the ODE of the sphere (solve_ivp, Radau,
    1e-11). The scheme is of first order in time: the error halves with the step (0.04, 0.02, 0.01 s; quadratic elements, 16)."""

    p_of_t = lambda t: 4e3 * min(t / 0.2, 1.0)
    times = [0.5, 1.0, 1.5, 2.0]
    rows = []
    for alpha in (0.0, 0.3):
        ref = sphere_ode(lambda t, y: p_of_t(t), 2.0, alpha, times)
        errors = []
        for dt in (0.04, 0.02, 0.01):
            m = ve_sphere(16, 2, ViscoelasticLaw(G_VE, LAM_VE, ETA_VE, alpha))
            T, V, P, C = m.blow(2.0, dt, pressure=p_of_t)
            lam = np.interp(times, T, (V / m.V0) ** (1.0 / 3.0))
            errors.append(np.max(np.abs(lam / ref.y[0] - 1.0)))
        rate = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
        rows.append((alpha, ref.y[0][-1], errors, rate))
        assert 0.9 < rate.min() and rate.max() < 1.3 and errors[-1] < 1.2e-2
    for alpha, lam_end, errors, rate in rows:
        note(f"alpha = {alpha}: lambda(2 s) = {lam_end:.5f}; error con dt 0.04, 0.02, 0.01: " + ", ".join(f"{e:.2e}" for e in errors)
             + f" (órdenes {', '.join(f'{r:.2f}' for r in rate)})")


def test_viscoelastic_elastic_limit():

    """With lam = 1e12 s and no solvent the viscoelastic wall is neo-Hookean (c_i = lambda_i^2): driven by the volume through the pressure
    maximum, its pressures are those of AxisymmetricMembrane with mu = G at every step, whatever the time step (to the tolerance of Newton)."""

    lam = np.linspace(1.05, 3.0, 40)
    m = ve_sphere(16, 2, ViscoelasticLaw(G_VE, 1e12, 0.0))
    times = np.linspace(1.0 / 40, 1.0, 40)
    T, V, P, C = m.blow(1.0, 1.0 / 40, volume=lambda t: m.V0 * np.interp(t, times, lam) ** 3, newton_tol=1e-11)
    e = sphere_centred(16, 2, NeoHookean(G_VE))
    Pe = e.inflate(e.V0 * lam ** 3)
    err = np.max(np.abs(P / Pe - 1.0))
    note(f"presión frente a la neo-Hookeana: {err:.1e}")
    assert err < 1e-9


def test_gas_supply():

    """The viscoelastic sphere blown from a line at 4 kPa (gauge) through a restriction (C = 1e-6 mol/(s Pa)) with a dead volume of 1e-5 m3:
    (p + p_atm)(V + V_dead) = N R T, dN/dt = C (p_line - p). lambda and p at 0.5, 1, 1.5, 2 s against the ODE of the sphere with N; first order
    in time (0.02 and 0.01 s)."""

    supply = GasSupply(4e3, 1e-6, T_gas=25.0, V_dead=1e-5)
    times = [0.5, 1.0, 1.5, 2.0]
    m0 = ve_sphere(16, 2, ViscoelasticLaw(G_VE, LAM_VE, ETA_VE))
    V0, RT = m0.V0, R_GAS * supply.T

    def pressure(t, y):
        return y[3] * RT / (V0 * y[0] ** 3 + supply.V_dead) - supply.p_atm

    def extra(t, y, D):
        return [supply.C * (4e3 - pressure(t, y))]

    extra.y0 = supply.moles(V0, 0.0)
    ref = sphere_ode(pressure, 2.0, 0.0, times, extra)
    p_ref = np.array([pressure(t, y) for t, y in zip(times, ref.y.T)])
    errors = []
    for dt in (0.02, 0.01):
        m = ve_sphere(16, 2, ViscoelasticLaw(G_VE, LAM_VE, ETA_VE))
        T, V, P, C = m.blow(2.0, dt, gas=supply)
        lam = np.interp(times, T, (V / m.V0) ** (1.0 / 3.0))
        p = np.interp(times, T, P)
        errors.append((np.max(np.abs(lam / ref.y[0] - 1.0)), np.max(np.abs(p / p_ref - 1.0))))
    note(f"lambda(2 s) = {ref.y[0][-1]:.5f}, p(2 s) = {p_ref[-1]:.1f} Pa; errores (lambda, p) con dt 0.02: {errors[0][0]:.2e}, {errors[0][1]:.2e}; "
         f"0.01: {errors[1][0]:.2e}, {errors[1][1]:.2e}")
    assert errors[1][0] < 0.6 * errors[0][0] and errors[1][1] < 0.6 * errors[0][1] and errors[1][0] < 1e-2 and errors[1][1] < 1e-2


def test_wall_thermal_column():

    """One column of a wall 1 mm thick at 200 C, blow air on the inside (20 W/m2K, 25 C) and the mold on the outside (2000 W/m2K, 20 C), for
    3 s: the mean and the two face temperatures against a fine method of lines (400 cells, solve_ivp); they converge with the cells (5, 10, 20,
    order about 2) and the energy of each step is the heat through the faces to round-off."""

    rho, cp, k, h = 950.0, 2200.0, 0.4, 1e-3
    R, Z, conn = line_meridian((R0, 0.0), (R0, R0), 1, 1)
    host = AxisymmetricMembrane(R, Z, conn, H, NeoHookean(MU))
    contact = np.array([True, True])

    def reference(t_end, n=400):
        dz = h / n
        U_in, U_out = 1 / (1 / 20.0 + dz / (2 * k)), 1 / (1 / 2000.0 + dz / (2 * k))

        def rhs(t, T):
            q = np.zeros(n)
            q[1:] += k / dz * (T[:-1] - T[1:])
            q[:-1] += k / dz * (T[1:] - T[:-1])
            q[0] += U_in * (25.0 - T[0])
            q[-1] += U_out * (20.0 - T[-1])
            return q / (rho * cp * dz)

        return solve_ivp(rhs, (0, t_end), np.full(n, 200.0), method='BDF', rtol=1e-10, atol=1e-10).y[:, -1]

    Tr = reference(3.0)
    ref = np.array([Tr.mean(), Tr[0], Tr[-1]])
    errors, balance = [], 0.0
    for cells in (5, 10, 20):
        th = WallThermal(host, 200.0, rho, cp, k, cells, h_inside=20.0, T_inside=25.0, h_contact=2000.0, T_mold=20.0)
        dt = 1e-3
        for _ in range(3000):
            E0 = rho * cp * h * th.T[0].mean()
            th.step(dt, np.array([h, h]), contact)
            dz = h / cells
            U_in, U_out = 1 / (1 / 20.0 + dz / (2 * k)), 1 / (1 / 2000.0 + dz / (2 * k))
            heat = dt * (U_in * (25.0 - th.T[0, 0]) + U_out * (20.0 - th.T[0, -1]))
            balance = max(balance, abs(rho * cp * h * th.T[0].mean() - E0 - heat) / (rho * cp * h * 200.0))
        # the faces of the column are its end cells: compare their centres with the reference interpolated there
        z = (np.arange(cells) + 0.5) / cells
        zr = (np.arange(400) + 0.5) / 400
        got = np.array([th.T[0].mean(), th.T[0, 0], th.T[0, -1]])
        want = np.array([ref[0], np.interp(z[0], zr, Tr), np.interp(z[-1], zr, Tr)])
        errors.append(np.max(np.abs(got - want)))
    rate = np.log2(errors[0] / errors[1]), np.log2(errors[1] / errors[2])
    note(f"media {ref[0]:.3f} C a 3 s; error de la media y de las celdas de las caras con 5, 10, 20 celdas: "
         + ", ".join(f"{e:.2e}" for e in errors) + f" C (órdenes {rate[0]:.2f}, {rate[1]:.2f}); balance de energía {balance:.1e}")
    assert errors[0] > errors[1] > errors[2] and errors[2] < 0.1 and balance < 1e-12


def test_viscous_tube_into_cylinder():

    """The case that the hyperelastic wall cannot follow (S2): a tube of radius 10 mm, 100 mm long and 2 mm thick, held at both ends, blown into a
    cylinder of radius 25 mm by a pressure that rises to 0.2 MPa in 50 ms, viscoelastic (one mode and a solvent). The middle bulges and touches
    first; the necks by the clamps, which jump in the elastic case, now move in finite time and reach the mold. Every free node ends stuck on the
    wall, the wall material is kept; the thickness in the middle with time steps of 2 and 1 ms agrees to 1 %. With the heat through the wall
    (Arrhenius shift, 10 layers, mold at 20 C) the wall on the mold cools while the clamped ends stay hot; at 4 s the middle is within 0.2 C of a
    lone column of its thickness on the mold since its time of contact (the wall thins before it touches, which the lone column leaves out)."""

    Rt, L, Ht, Rm = 0.01, 0.1, 2e-3, 0.025
    mold = MoldProfile([(Rt, 0.0), (Rm, 0.0), (Rm, L), (Rt, L)])
    pressure = lambda t: 2e5 * min(t / 0.05, 1.0)
    mids = []
    for dt in (2e-3, 1e-3):
        R, Z, conn = line_meridian((Rt, 0.0), (Rt, L), 40, 2)
        m = ViscoelasticMembrane(R, Z, conn, Ht, ViscoelasticLaw(1e5, 1.0, 1e4))
        m.fix([0, len(R) - 1])
        T, V, P, C = m.blow(0.5, dt, pressure=pressure, mold=mold)
        d, _ = mold.signed_distance(m.x[m.stuck])
        first = np.flatnonzero(m.stuck_time == np.nanmin(m.stuck_time))
        mids.append(m.thickness()[40] / Ht)
        assert m.stuck[1:-1].all() and np.max(np.abs(d)) < 1e-12 and 40 in first
        assert abs(m.polymer_volume() / m.polymer_volume(m.X) - 1.0) < 1e-12
    note(f"todo el tubo en el molde (primer contacto en el centro); espesor en el centro {mids[0]:.5f} y {mids[1]:.5f} H con dt 2 y 1 ms")
    assert abs(mids[0] / mids[1] - 1.0) < 1e-2
    from Source.Physics.Rheology import arrhenius_shift
    R, Z, conn = line_meridian((Rt, 0.0), (Rt, L), 40, 2)
    m = ViscoelasticMembrane(R, Z, conn, Ht, ViscoelasticLaw([8e4, 2e4], [0.1, 1.0], 1e3, shift=arrhenius_shift(3000.0, 200.0)), layers=10)
    m.fix([0, len(R) - 1])
    th = WallThermal(m, 200.0, 950.0, 2200.0, 0.4, cells=10, h_inside=20.0, T_inside=25.0, h_outside=10.0, T_outside=25.0, h_contact=2000.0,
                     T_mold=20.0)
    m.blow(4.0, 2e-3, pressure=pressure, mold=mold, thermal=th)
    Tm = th.mean()
    # the middle on its own: a column of its final thickness on the mold from its time of contact (before it, 14 ms in the air at 10 W/m2K)
    host = AxisymmetricMembrane(*line_meridian((Rt, 0.0), (Rt, Rt), 1, 1), Ht, NeoHookean(MU))
    alone = WallThermal(host, 200.0, 950.0, 2200.0, 0.4, cells=10, h_inside=20.0, T_inside=25.0, h_contact=2000.0, T_mold=20.0)
    h_mid = m.thickness()[40]
    steps = int(round((4.0 - m.stuck_time[40]) / 2e-3))
    for _ in range(steps):
        alone.step((4.0 - m.stuck_time[40]) / steps, np.array([h_mid, h_mid]), np.array([True, True]))
    note(f"con calor: a 4 s la pared en el molde está entre {Tm[m.stuck].min():.1f} y {Tm[m.stuck].max():.1f} C; el centro, {Tm[40]:.2f} C frente a "
         f"{alone.mean()[0]:.2f} C de una columna sola de su espesor; los extremos sujetos, a {Tm[~m.stuck].min():.1f} C")
    assert m.stuck[1:-1].all() and abs(Tm[40] - alone.mean()[0]) < 0.2 and Tm[~m.stuck].min() > 150.0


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
