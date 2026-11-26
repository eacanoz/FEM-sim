"""The 3D membrane of blow molding (Source/Physics/Membrane3D.py, stage S5 of docs/PLAN_SOPLADO.md), against exact solutions and against the
axisymmetric membrane: the signed distance to a mold of triangles; the octant of a neo-Hookean sphere through its pressure maximum (the elastic
limit of the melt), orders 2 and 4 with triangles of 3 and 6 nodes; the viscoelastic sphere (Maxwell and Giesekus) against its ODE; a tube in plane
strain blown into a square prism against the exact sticking solution (the free corners are arcs of uniform stretch); a sphere blown into a
concentric sphere; a sphere blown into a cylinder and a tube held at both ends blown into a cylinder in 3D against the same in
axisymmetry; the hand-over of the parison to 3D and the VTK output.

Run from the project root:  python -u Test/test_membrane3d.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from Source.Physics.Membrane import MoldProfile, ViscoelasticLaw, ViscoelasticMembrane, arc_meridian, line_meridian
from Source.Physics.Membrane3D import Membrane3D, MoldSurface
from Source.Pre_processing.MembraneMesh import merge, octant_sphere, rectangle, revolve

START = time.perf_counter()
MU, H, R0 = 1.0e6, 1.0e-3, 0.02


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def octant(n, order, law, wrinkle=None, radius=R0):

    """The octant x, y, z >= 0 of a sphere with its three symmetry planes."""

    X, T = octant_sphere(radius, n, order)
    m = Membrane3D(X, T, H, law, wrinkle=wrinkle)
    m.fix_where(lambda x, y, z: np.abs(x) < 1e-12, 0, 0.0)
    m.fix_where(lambda x, y, z: np.abs(y) < 1e-12, 1, 0.0)
    m.fix_where(lambda x, y, z: np.abs(z) < 1e-12, 2, 0.0)
    return m


def elastic(mu=MU):
    return ViscoelasticLaw(mu, 1e12)                                   # A frozen: neo-Hookean with mu = G


def test_mold_surface_signed_distance():

    """The two walls x = 2 and y = 3 of a box (normals into the cavity), each two triangles: inside, beyond a wall, beyond the edge where they
    meet (the mean normal) and on a wall; the closest points. Also a wall made of triangles as long as the box, where the nearest centroid is
    not the nearest triangle (the search is exact)."""

    walls = merge(rectangle((2.0, -3.0, -1.0), (0, 0, 2.0), (0, 6.0, 0), 1, 1), rectangle((-2.0, 3.0, -1.0), (4.0, 0, 0), (0, 0, 2.0), 1, 1))
    mold = MoldSurface(*walls)
    x = np.array([[1.0, 1.0, 0.0], [2.5, 1.0, 0.2], [2.3, 3.4, 0.0], [2.0, 0.5, 0.3], [1.5, 2.9, -0.5]])
    d, q = mold.signed_distance(x)
    exact_d = np.array([1.0, -0.5, -0.5, 0.0, 0.1])
    exact_q = np.array([[2.0, 1.0, 0.0], [2.0, 1.0, 0.2], [2.0, 3.0, 0.0], [2.0, 0.5, 0.3], [1.5, 3.0, -0.5]])
    tall = MoldSurface(*revolve(np.array([1.0, 1.0]), np.array([0.0, 10.0]), 48, 1, 0.0, np.pi / 2))
    dt, _ = tall.signed_distance(np.array([[1.01, 0.0, 5.0], [0.0, 0.99, 9.9]]))
    note(f"distancias {np.round(d, 12)}; pared de triángulos largos: {np.round(dt, 6)}")
    assert np.max(np.abs(d - exact_d)) < 1e-12 and np.max(np.abs(q - exact_q)) < 1e-12
    assert abs(dt[0] + 0.01) < 1e-9 and abs(dt[1] - 0.01) < 2e-4


def test_sphere_octant_elastic():

    """An octant of the sphere with the elastic limit of the melt (lam = 1e12 s, G = mu), driven by the volume from lambda = 1.05 to 3 through the
    pressure maximum: p against 2 mu H / R0 (l^-1 - l^-7); the error falls with order 2 (3-node triangles, 4, 8, 16 divisions) and about 4
    (6-node triangles)."""

    lam = np.linspace(1.05, 3.0, 40)
    exact = 2 * MU * H / R0 * (1 / lam - lam ** -7)
    rows = []
    for order in (1, 2):
        errors = []
        for n in (4, 8, 16):
            m = octant(n, order, elastic())
            times = np.linspace(1 / 40, 1, 40)
            _, _, P, _ = m.blow(1.0, 1 / 40, volume=lambda t: m.V0 * np.interp(t, times, lam) ** 3, newton_tol=1e-10)
            errors.append(np.max(np.abs(P / exact - 1)))
        rate = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
        rows.append((order, errors, rate))
        assert rate.min() > (1.8 if order == 1 else 3.5)
    note("; ".join(f"triángulos de {3 * o} nodos: " + ", ".join(f"{e:.1e}" for e in errs) + f" (órdenes {', '.join(f'{r:.2f}' for r in rate)})"
                   for o, errs, rate in rows))
    assert rows[1][1][-1] < 1e-5


def test_viscoelastic_sphere_3d_against_ode():

    """The viscoelastic sphere of Test/test_membrane.py (one mode and a solvent, Maxwell and Giesekus alpha = 0.3, pressure up to 4 kPa) as an
    octant in 3D: lambda(t) at 0.5, 1, 1.5, 2 s against the ODE, to the first-order error of the time step (the same as the axisymmetric
    membrane: 1e-2 with dt = 0.01 s), halving with the step."""

    from test_membrane import sphere_ode, G_VE, LAM_VE, ETA_VE
    p_of_t = lambda t: 4e3 * min(t / 0.2, 1.0)
    times = [0.5, 1.0, 1.5, 2.0]
    out = []
    for alpha in (0.0, 0.3):
        ref = sphere_ode(lambda t, y: p_of_t(t), 2.0, alpha, times)
        errs = []
        for dt in (0.02, 0.01):
            m = octant(8, 2, ViscoelasticLaw(G_VE, LAM_VE, ETA_VE, alpha))
            T, V, _, _ = m.blow(2.0, dt, pressure=p_of_t)
            errs.append(np.max(np.abs(np.interp(times, T, (V / m.V0) ** (1 / 3)) / ref.y[0] - 1)))
        out.append((alpha, errs))
        assert 1.6 < errs[0] / errs[1] < 2.4 and errs[1] < 1.3e-2
    note("; ".join(f"alpha = {a}: dt 0.02 {e[0]:.2e}, 0.01 {e[1]:.2e}" for a, e in out))


def test_tube_into_square_prism_exact():

    """A tube of radius 20 mm (a quarter, z held: plane strain) blown into a prism of square section 80 mm until the corners have a radius of
    4 mm. The circle touches the four sides at once (h = H R0 / a), then the free corners are arcs of uniform stretch tangent to both walls, and
    the material that sticks at a distance rho from a corner has h = H (R0 / rho) (rho / a)^(4/pi) (the exact sticking solution, as the box of
    Test/test_membrane.py). Away from the corners the error falls with order 2 (8, 16, 32 elements of 6 nodes around the quarter)."""

    a, L = 0.04, 0.01
    mold = MoldSurface(*merge(rectangle((a, -a, -L), (0, 0, 3 * L), (0, 2 * a, 0), 1, 1), rectangle((-a, a, -L), (2 * a, 0, 0), (0, 0, 3 * L), 1, 1)))
    rho_end = 0.1 * a
    V_end = L * (a * a - rho_end ** 2 * (1 - np.pi / 4))
    rows = []
    for nth in (8, 16, 32):
        R, Z, _ = line_meridian((R0, 0.0), (R0, L), 1, 2)
        X, T = revolve(R, Z, nth, 2, 0.0, np.pi / 2)
        m = Membrane3D(X, T, H, elastic())
        m.fix(np.arange(m.n), 2)
        m.fix_where(lambda x, y, z: np.abs(y) < 1e-12, 1, 0.0)
        m.fix_where(lambda x, y, z: np.abs(x) < 1e-12, 0, 0.0)
        V0 = m.V0
        m.blow(1.0, 0.02, volume=lambda t: V0 + (V_end - V0) * t, mold=mold, newton_tol=1e-10)
        h = m.thickness()
        s = m.stuck & (m.X[:, 2] < 1e-12)
        x = m.x[s]
        on_x = np.abs(x[:, 0] - a) < 1e-9
        rho = np.where(on_x, a - x[:, 1], a - x[:, 0])
        err = np.abs(h[s] / (H * (R0 / rho) * (rho / a) ** (4 / np.pi)) - 1)
        first = m.X[m.stuck_time == np.nanmin(m.stuck_time)]
        rows.append((nth, err[rho > 0.5 * a].max(), np.median(err)))
        assert np.all((np.abs(first[:, 0]) < 1e-12) | (np.abs(first[:, 1]) < 1e-12))           # the midpoints of the sides first
    note("; ".join(f"{n} elementos: lejos de las esquinas {e:.2e}, mediana {md:.2e}" for n, e, md in rows))
    far = [r[1] for r in rows]
    assert far[0] > far[1] > far[2] and far[2] < 1.5e-3 and np.log2(far[1] / far[2]) > 1.5


def test_pinch_then_blow():

    """The mold closing on the tube of the previous test (a quarter, 10 x 2 elements of 6 nodes): over 50 ms the bottom ring is taken to the
    seam of the pinch (prescribe), the quarter circle laid flat on y = 0 with its length (x = R (pi/2 - theta)), while 5 kPa of support air keep
    the tube round (a membrane has no bending stiffness: without it the whole tube flattens). Then 0.2 MPa blows it into a cylinder with a flat
    bottom. At the end of the closing the seam is where it was taken and the flattening stays at the bottom (the rings 40 mm up are round to
    5 %); after the blow every free node is on the mold, the wall material is kept, and the bottom is not axisymmetric (25 mm up the wall is
    thicker along the seam than across it) while the middle is."""

    Rt, L, Ht, Rm, t_close = 0.01, 0.1, 2e-3, 0.025, 0.05
    law = ViscoelasticLaw(1e5, 1.0, 1e4)
    pressure = lambda t: 5e3 * min(t / 0.01, 1.0) if t <= t_close else 5e3 + 1.95e5 * min((t - t_close) / 0.05, 1.0)
    R, Z, _ = line_meridian((Rt, 0.0), (Rt, L), 10, 2)
    X, T = revolve(R, Z, 2, 2, 0.0, np.pi / 2)
    m = Membrane3D(X, T, Ht, law)
    m.fix_where(lambda x, y, z: np.abs(y) < 1e-12, 1, 0.0)
    m.fix_where(lambda x, y, z: np.abs(x) < 1e-12, 0, 0.0)
    m.fix_where(lambda x, y, z: np.abs(z - L) < 1e-12)
    bottom = np.flatnonzero(np.abs(m.X[:, 2]) < 1e-12)
    theta = np.arctan2(m.X[bottom, 1], m.X[bottom, 0])
    start = m.X[bottom].copy()
    seam = np.column_stack([Rt * (np.pi / 2 - theta), 0 * theta, 0 * theta])

    def path(t):
        u = min(t / t_close, 1.0)
        u = u * u * (3 - 2 * u)
        return (1 - u) * start + u * seam

    m.prescribe(bottom, path)
    held = m.fixed.reshape(-1, 3).all(axis=1)
    side = revolve(np.array([Rm, Rm]), np.array([0.0, L]), 96, 1, 0.0, np.pi / 2)
    floor = rectangle((0.0, 0.0, 0.0), (1.05 * Rm, 0.0, 0.0), (0.0, 1.05 * Rm, 0.0), 8, 8)
    top = revolve(np.array([Rm, Rt]), np.array([L, L]), 96, 1, 0.0, np.pi / 2)
    mold = MoldSurface(*merge(side, floor, top))
    closed = {}

    def at_close(mb):
        if 'x' not in closed and mb.t >= t_close - 1e-12:
            closed['x'] = mb.x.copy()

    m.blow(0.4, 2e-3, pressure=pressure, mold=mold, on_step=at_close)
    xc = closed['x']
    err_seam = np.max(np.abs(xc[bottom] - seam))
    ring = np.abs(m.X[:, 2] - 0.04) < 1e-9
    roundness = abs(xc[ring, 0].max() / xc[ring, 1].max() - 1)
    h = m.thickness()
    th = np.arctan2(m.X[:, 1], m.X[:, 0])
    def ratio(z0):
        r = np.abs(m.X[:, 2] - z0) < 1e-9
        return h[r & (np.abs(th) < 1e-9)].mean() / h[r & (np.abs(th - np.pi / 2) < 1e-9)].mean()
    low, mid = ratio(0.025), ratio(0.05)
    note(f"costura {err_seam:.1e} m; anillo a 40 mm redondo a {roundness:.1e}; pegados {int(m.stuck[~held].sum())} de {int((~held).sum())}; "
         f"espesor a lo largo / a través de la costura: {low:.3f} a 25 mm, {mid:.4f} a 50 mm")
    assert err_seam < 1e-12 and roundness < 0.05 and m.stuck[~held].all()
    assert abs(m.polymer_volume() / m.polymer_volume(m.X) - 1) < 1e-12 and low > 1.03 and abs(mid - 1) < 0.01


def test_sphere_into_concentric_sphere_3d():

    """The octant of the sphere blown (elastic limit) into the octant of a concentric spherical mold of radius 2.5 R0 (40 x 40 flat triangles,
    which enclose 0.1 % less than the sphere; the volume is driven to 99.995 % of theirs, the last pockets between facets left free): most
    nodes touch it within a small change of volume (the facets spread the contacts), the first at the pressure of the free sphere, and the
    stuck wall has h = H / lambda^2."""

    Rm = 2.5 * R0
    Xm, Tm = octant_sphere(Rm, 40, 1)
    mold = MoldSurface(Xm, Tm, flip=True)
    A, B, Cm = Xm[Tm[:, 0]], Xm[Tm[:, 1]], Xm[Tm[:, 2]]
    V_mold = np.sum(np.einsum('kd,kd->k', (A + B + Cm) / 3, np.cross(B - A, Cm - A))) / 6      # the polyhedron (the symmetry planes add 0)
    m = octant(8, 2, elastic())
    V0 = m.V0
    T, V, P, C = m.blow(1.0, 0.05, volume=lambda t: V0 + (0.99995 * V_mold - V0) * t, mold=mold, newton_tol=1e-10)
    lam = Rm / R0
    err_p = abs(P[np.argmax(C > 0)] / (2 * MU * H / R0 * (1 / lam - lam ** -7)) - 1)
    err_h = np.max(np.abs(m.thickness()[m.stuck] * lam ** 2 / H - 1))
    spread = np.ptp(m.stuck_volume[m.stuck]) / np.nanmin(m.stuck_volume)
    note(f"pegados {int(m.stuck.sum())} de {m.n}, volúmenes de contacto dentro de {spread:.1e}; p del primer contacto {err_p:.1e}; espesor {err_h:.1e}")
    assert m.stuck.sum() > 0.7 * m.n and spread < 3e-3 and err_p < 2e-3 and err_h < 3e-3


def test_sphere_into_cylinder_3d_equals_axisymmetric():

    """The viscoelastic sphere (one mode and a solvent) blown by 20 kPa reached in 50 ms into a cylinder of radius 2 R0 and height 5 R0, as an
    octant in 3D and in axisymmetry: the thickness of the 3D wall against the axisymmetric one at the same polar angle (median, equator,
    pole)."""

    Rc, Hc = 2.0 * R0, 2.5 * R0
    law = ViscoelasticLaw(1e5, 1.0, 1e4)
    pressure = lambda t: 2e4 * min(t / 0.05, 1.0)
    R, Z, conn = arc_meridian(R0, 0.0, np.pi, 32, 2)
    a = ViscoelasticMembrane(R, Z, conn, H, law)
    a.fix([0, len(R) - 1], 0, 0.0)
    a.fix((len(R) - 1) // 2, 1)
    a.blow(0.6, 2e-3, pressure=pressure, mold=MoldProfile([(0.0, -Hc), (Rc, -Hc), (Rc, Hc), (0.0, Hc)]))
    side = revolve(np.array([Rc, Rc]), np.array([0.0, Hc]), 48, 1, 0.0, np.pi / 2)
    lid = rectangle((0.0, 0.0, Hc), (0.0, 1.05 * Rc, 0.0), (1.05 * Rc, 0.0, 0.0), 8, 8)       # closed over the axis (a lid with a hole at
    m = octant(8, 2, law)                                                                          # the pole spoils its contact)
    m.blow(0.6, 2e-3, pressure=pressure, mold=MoldSurface(*merge(side, lid)))
    h3, ha = m.thickness(), a.thickness()
    ang3 = np.arccos(np.clip(m.X[:, 2] / R0, -1, 1))
    anga = np.arccos(np.clip(-a.X[:, 1] / R0, -1, 1))
    diff = np.abs(h3 / np.interp(np.pi - ang3, anga, ha) - 1)
    eq = abs(h3[np.abs(m.X[:, 2]) < 1e-12].mean() / ha[(a.n - 1) // 2] - 1)
    pole = abs(h3[np.argmax(m.X[:, 2])] / ha[-1] - 1)
    note(f"pegados {int(m.stuck.sum())} de {m.n} en 3D; espesor frente al axisimétrico: mediana {np.median(diff):.1e}, ecuador {eq:.1e}, "
         f"polo {pole:.1e} (con 4 veces más nodos: 1.3e-3 y 3.3e-3)")
    assert m.stuck.sum() > 0.95 * m.n and np.median(diff) < 2e-2 and eq < 2.5e-2 and pole < 2.5e-2


def test_clamped_tube_3d_equals_axisymmetric():

    """The tube held at both ends of Test/test_membrane.py (radius 10 mm, 100 mm long, 2 mm thick, viscoelastic, 0.2 MPa reached in 50 ms) blown
    into a cylinder of radius 25 mm, as a quarter in 3D (10 x 2 elements of 6 nodes; the mold of 96 facets per quarter) and in axisymmetry. The
    middle bulges and touches first, the contact spreads to the ends, every free node ends on the wall. In the middle 70 % of the length the 3D
    thickness is the axisymmetric one and does not change around (to the mesh); by the clamps, where the wall lies down on the end faces and is
    compressed around, the 3D wall departs from axisymmetry (it may wrinkle, which a meridian cannot)."""

    Rt, L, Ht, Rm = 0.01, 0.1, 2e-3, 0.025
    pressure = lambda t: 2e5 * min(t / 0.05, 1.0)
    law = ViscoelasticLaw(1e5, 1.0, 1e4)
    R, Z, conn = line_meridian((Rt, 0.0), (Rt, L), 10, 2)
    a = ViscoelasticMembrane(R, Z, conn, Ht, law)
    a.fix([0, len(R) - 1])
    a.blow(0.5, 2e-3, pressure=pressure, mold=MoldProfile([(Rt, 0.0), (Rm, 0.0), (Rm, L), (Rt, L)]))
    prof = np.array([(Rt, 0.0), (Rm, 0.0), (Rm, L), (Rt, L)])
    mold = MoldSurface(*revolve(prof[:, 0], prof[:, 1], 96, 1, 0.0, np.pi / 2))
    X, T = revolve(R, Z, 2, 2, 0.0, np.pi / 2)
    m = Membrane3D(X, T, Ht, law)
    m.fix_where(lambda x, y, z: (np.abs(z) < 1e-12) | (np.abs(z - L) < 1e-12))
    m.fix_where(lambda x, y, z: np.abs(y) < 1e-12, 1, 0.0)
    m.fix_where(lambda x, y, z: np.abs(x) < 1e-12, 0, 0.0)
    held = m.fixed.reshape(-1, 3).all(axis=1)                                 # the clamped ends, before any node sticks
    m.blow(0.5, 2e-3, pressure=pressure, mold=mold)
    th = m.thickness().reshape(len(R), -1)
    ha = a.thickness()
    z = m.X[:, 2].reshape(len(R), -1)[:, 0]
    inner = (z > 0.15 * L) & (z < 0.85 * L)
    diff = np.abs(th[:, 0] / ha - 1.0)
    around = np.ptp(th, axis=1) / th.mean(axis=1)
    mid = len(R) // 2
    note(f"pegados {int(m.stuck.sum())} de {int((~held).sum())} libres; centro {th[mid, 0] / Ht:.5f} H (axisimétrico {ha[mid] / Ht:.5f}); "
         f"70 % central: diferencia {diff[inner].max():.1e}, variación alrededor {around[inner].max():.1e}; junto a las mordazas "
         f"{diff[~inner].max():.1e} y {around[~inner].max():.1e}")
    assert m.stuck[~held].all() and abs(th[mid, 0] / ha[mid] - 1) < 1e-2 and diff[inner].max() < 4e-2 and around[inner].max() < 5e-2


def test_parison_hand_over_3d():

    """The programmed parison of Test/test_parison.py handed over to a quarter of a 3D membrane: the wall material is that of the axisymmetric
    hand-over (to the 4 of the quarter), the thickness of every node that of its meridian node, and the conformation of every Gauss point gives
    back the axial, hoop and thickness components of its slice along the meridian and around (A t.t, A h.h, A33), to 1e-6 (the normal of a
    curved 6-node triangle is not exactly normal to the hoop direction)."""

    from test_parison import programmed
    p = programmed()
    flat = p.to_membrane(10, 2)
    m = p.to_membrane3d(10, 6, 2, 0.0, np.pi / 2)
    err_v = abs(4 * m.polymer_volume() / flat.polymer_volume() - 1)
    err_h = np.max(np.abs(m.H.reshape(len(flat.H), -1) / flat.H[:, None] - 1))
    A = m.A[..., 0, 0, :]                                                     # one layer, the first mode
    pg = np.einsum('gk,ekd->egd', m.N, m.X[m.conn])
    hoop = np.stack([-pg[..., 1], pg[..., 0], 0 * pg[..., 0]], -1)
    hoop /= np.linalg.norm(hoop, axis=-1)[..., None]
    axial = np.cross(hoop, m.n_ref)
    def along(d):
        q = np.einsum('egd,egda->ega', d, m.frame)
        return A[..., 0] * q[..., 0] ** 2 + A[..., 1] * q[..., 1] ** 2 + 2 * A[..., 2] * q[..., 0] * q[..., 1]
    s_nodes = np.repeat(np.linspace(0.0, p.length(), 21), m.n // 21)
    sg = np.einsum('gk,ek->eg', m.N, s_nodes[m.conn])
    k = np.clip(np.searchsorted(np.cumsum(p.vol / p.A0 * p.lam), sg), 0, len(p.vol) - 1)
    c = p.c[k][..., 0, :]
    err_c = max(np.max(np.abs(along(axial) - c[..., 0])), np.max(np.abs(along(hoop) - c[..., 1])), np.max(np.abs(m.A33[..., 0, 0] - c[..., 2])))
    note(f"material {err_v:.1e}, espesor {err_h:.1e}, conformación {err_c:.1e} (axial hasta {c[..., 0].max():.4f})")
    assert err_v < 1e-4 and err_h < 1e-12 and err_c < 1e-6


def test_vtk_output():

    """The surface written to VTK (6-node triangles: VTK type 22) with the thickness and the contact fields."""

    import tempfile
    m = octant(2, 2, elastic())
    path = os.path.join(tempfile.mkdtemp(), 'membrana.vtu')
    m.write_vtu(path, prueba=np.arange(m.n))
    text = open(path, encoding='utf-8').read()
    note(f"{os.path.getsize(path)} bytes")
    assert f'NumberOfPoints="{m.n}"' in text and 'Name="espesor"' in text and 'Name="prueba"' in text and 'Name="types"' in text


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
