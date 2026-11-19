"""Linear elastic solid with an initial strain (Source/Physics/Elasticity.py), the core of the warpage. Against exact solutions: the patch test
of uniaxial tension on tet4, tet10, hex8 and hex27; a free plate with a strain that is linear through the thickness, which bends into a
paraboloid with no stress at all (exact with the quadratic elements); the same plate held at its edges, whose stress is -E eps*(z)/(1 - nu)
(exact for a linear eps*, second order for a quadratic one); and the bimetallic strip of Timoshenko (curvature from the equilibrium of
force and moment of the two layers, and from the closed formula).

Run from the project root:  python -u Test/test_elasticity.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Physics.Elasticity import Elasticity, isotropic_stiffness, isotropic_strain
from Source.enums import ElementType

START = time.perf_counter()
E, NU = 1.0e5, 0.3


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def box(dim, div, element_type, order=1, origin=(0.0, 0.0, 0.0)):
    mesh = Mesh()
    mesh.generate3DMesh(dim, div, element_type, order, origin)
    return mesh


KINDS = (('tet4', ElementType.tetrahedron, 1), ('tet10', ElementType.tetrahedron, 2), ('hex8', ElementType.hexahedron, 1),
         ('hex27', ElementType.hexahedron, 2))


def test_patch_uniaxial():

    """Block 2 x 1 x 1 pulled by a prescribed ux = 0.01 on x = L (symmetry planes at x = y = z = 0): u = (e x, -nu e y, -nu e z) and a uniform stress
    sigma_xx = E e, to round-off on the four element types."""

    out = []
    e = 0.01 / 2.0
    for name, kind, order in KINDS:
        mesh = box((2.0, 1.0, 1.0), (3, 2, 2), kind, order)
        solid = Elasticity(mesh, E=E, nu=NU)
        solid.fix_where(lambda x, y, z: x < 1e-12, [0])
        solid.fix_where(lambda x, y, z: y < 1e-12, [1])
        solid.fix_where(lambda x, y, z: z < 1e-12, [2])
        solid.fix_where(lambda x, y, z: x > 2.0 - 1e-12, [0], 0.01)
        u = solid.solve()
        X = solid.disc.node_xy
        exact = np.column_stack([e * X[:, 0], -NU * e * X[:, 1], -NU * e * X[:, 2]])
        sigma = solid.stress()
        err_u = np.max(np.abs(u - exact)) / 0.01
        err_s = max(np.max(np.abs(sigma[..., 0] - E * e)), np.max(np.abs(sigma[..., 1:]))) / (E * e)
        out.append((name, err_u, err_s))
        assert err_u < 1e-12 and err_s < 1e-10
    note("; ".join(f"{n}: u {a:.1e}, stress {b:.1e}" for n, a, b in out))


def rigid_removed(solid, u):

    """The displacement u without its rigid modes (the centroid and the rotation that the free solve held fixed)."""

    X = solid.disc.node_xy
    c = X.mean(axis=0)
    phi = np.zeros((3 * solid.n, 6))
    for a in range(3):
        phi[a::3, a] = 1.0
    r = X - c
    phi[1::3, 3], phi[2::3, 3] = -r[:, 2], r[:, 1]
    phi[0::3, 4], phi[2::3, 4] = r[:, 2], -r[:, 0]
    phi[0::3, 5], phi[1::3, 5] = -r[:, 1], r[:, 0]
    R = solid._rigid_constraints()
    coeff = np.linalg.solve(R @ phi, R @ np.asarray(u).reshape(-1))
    return (np.asarray(u).reshape(-1) - phi @ coeff).reshape(-1, 3)


def test_free_plate_bends_without_stress():

    """A free plate 40 x 40 x 4 mm (z from -2 to 2) with the eigenstrain a + b z in the three diagonal components (a = 1e-3, b = 2e-2 1/mm): the
    solution is the paraboloid u = ((a + b z) x, (a + b z) y, a z + b z^2 / 2 - b (x^2 + y^2) / 2) with no stress; the quadratic elements
    reproduce it (displacement 1e-12 of the largest, stress 1e-9 of E b h) and the curvature (the second derivative of the deflection, with the sign of eps(z) = e0 + k z) is b."""

    a, b = 1e-3, 2e-2
    out = []
    for name, kind, order in KINDS[1::2]:                                                   # tet10, hex27
        mesh = box((40.0, 40.0, 4.0), (4, 4, 2), kind, order, origin=(-20.0, -20.0, -2.0))
        solid = Elasticity(mesh, E=E, nu=NU)
        solid.set_eigenstrain(lambda x, y, z: np.stack([a + b * z, a + b * z, a + b * z, 0 * z, 0 * z, 0 * z], axis=-1))
        u = solid.solve()
        X = solid.disc.node_xy
        exact = np.column_stack([(a + b * X[:, 2]) * X[:, 0], (a + b * X[:, 2]) * X[:, 1], a * X[:, 2] + b * X[:, 2] ** 2 / 2 - b * (X[:, 0] ** 2 + X[:, 1] ** 2) / 2])
        exact = rigid_removed(solid, exact)
        err_u = np.max(np.abs(u - exact)) / np.max(np.abs(exact))
        err_s = np.max(np.abs(solid.stress())) / (E * b * 4.0)
        line = np.abs(X[:, 1]) < 1e-9
        kappa = -2.0 * np.polyfit(X[line, 0], u[line, 2], 2)[0]                              # eps(z) = e0 + k z, and k = -w''
        out.append((name, err_u, err_s, kappa))
        assert err_u < 1e-11 and err_s < 1e-8
    note("; ".join(f"{n}: u {a_:.1e}, stress {s:.1e}" for n, a_, s, _ in out) + f"; curvature of the midline {out[-1][3]:.5f} against b = {b}")


def test_held_plate_stress():

    """The plate held by rollers at its edges (u_x = 0 on the x faces, u_y = 0 on the y faces, one node against u_z): u_x = u_y = 0 and the stress
    sigma_xx = sigma_yy = -E eps*(z) / (1 - nu), sigma_zz = 0. With eps* linear in z, exact on tet10 and hex27 (1e-8); with eps* quadratic,
    the error falls with the layers of the mesh by at least 6 from 2 to 8."""

    b = 1e-2
    out = {}
    for name, kind, order in KINDS[1::2]:
        for nz in (2, 4, 8):
            mesh = box((8.0, 8.0, 4.0), (2, 2, nz), kind, order, origin=(-4.0, -4.0, -2.0))
            for shape, f in (('lineal', lambda z: b * z), ('cuadratica', lambda z: b * (z * z - 4.0 / 3.0) / 2.0)):
                solid = Elasticity(mesh, E=E, nu=NU)
                solid.set_eigenstrain(lambda x, y, z, f=f: np.stack([f(z), f(z), f(z), 0 * z, 0 * z, 0 * z], axis=-1))
                solid.fix_where(lambda x, y, z: np.abs(np.abs(x) - 4.0) < 1e-12, [0])
                solid.fix_where(lambda x, y, z: np.abs(np.abs(y) - 4.0) < 1e-12, [1])
                solid.fix_where(lambda x, y, z: (np.abs(x) < 1e-12) & (np.abs(y) < 1e-12) & (z < -2.0 + 1e-12), [2])
                solid.solve()
                sig = solid.stress()
                z = solid.disc.x_gp[..., 2]
                exact = -E * f(z) / (1.0 - NU)
                err = max(np.max(np.abs(sig[..., 0] - exact)), np.max(np.abs(sig[..., 1] - exact)), np.max(np.abs(sig[..., 2]))) / (E * b * 2.0)
                out[(name, shape, nz)] = err
    for name in ('tet10', 'hex27'):
        assert out[(name, 'lineal', 2)] < 1e-8 and out[(name, 'lineal', 8)] < 1e-8
        assert out[(name, 'cuadratica', 8)] < out[(name, 'cuadratica', 2)] / 6.0
    note("; ".join(f"{k[0]} {k[1]} nz={k[2]}: {v:.1e}" for k, v in out.items() if k[1] == 'cuadratica' or k[2] == 2))


def bimetal_reference(E1, a1, t1, E2, a2, t2, dT):

    """Curvature of a free two-layer strip (the layer 1 at the bottom, z from 0 to t1; the layer 2 on top) by the equilibrium of the force and
    the moment of eps(z) = e0 + k z with the eigenstrain a dT in each layer (beam theory, nu = 0), and the closed formula of Timoshenko."""

    z = [(0.0, t1, E1, a1), (t1, t1 + t2, E2, a2)]
    A = np.zeros((2, 2)); r = np.zeros(2)
    for lo, hi, Ei, ai in z:
        A[0] += Ei * np.array([hi - lo, (hi ** 2 - lo ** 2) / 2])
        A[1] += Ei * np.array([(hi ** 2 - lo ** 2) / 2, (hi ** 3 - lo ** 3) / 3])
        r += Ei * ai * dT * np.array([hi - lo, (hi ** 2 - lo ** 2) / 2])
    e0, k = np.linalg.solve(A, r)
    m, n, h = t1 / t2, E1 / E2, t1 + t2
    timoshenko = 6.0 * (a2 - a1) * dT * (1 + m) ** 2 / (h * (3 * (1 + m) ** 2 + (1 + m * n) * (m ** 2 + 1.0 / (m * n))))
    return k, timoshenko


def test_bimetal_strip():

    """The strip of Timoshenko: two layers of 0.5 mm (E = 2e5 and 7e4 MPa, alpha = 1.2e-5 and 2.4e-5 1/K, nu = 0) 24 mm long and 1 mm wide,
    free, after dT = 100 K: the curvature of the bottom face over the central half of the strip against the equilibrium of the layers
    and the closed formula of Timoshenko, within 1 % (hex27; the strip is thin: its ends disturb the curvature over about one thickness)."""

    E1, E2, a1, a2, t, L, W, dT = 2.0e5, 7.0e4, 1.2e-5, 2.4e-5, 0.5, 24.0, 1.0, 100.0
    mesh = box((L, W, 2 * t), (48, 1, 8), ElementType.hexahedron, 2, origin=(-L / 2, -W / 2, -t))
    C1, C2 = isotropic_stiffness(E1, 0.0), isotropic_stiffness(E2, 0.0)
    Cel = np.array([C1 if c < 0 else C2 for c in mesh.coords[mesh.conn].mean(axis=1)[:, 2]])
    solid = Elasticity(mesh, C=Cel)
    eps = np.array([isotropic_strain((a1 if c < 0 else a2) * dT) for c in mesh.coords[mesh.conn].mean(axis=1)[:, 2]])
    solid.set_eigenstrain(eps, at='element')
    u = solid.solve()
    X = solid.disc.node_xy
    bottom = (X[:, 2] < -t + 1e-9) & (np.abs(X[:, 1]) < 1e-9) | (X[:, 2] < -t + 1e-9) & (np.abs(X[:, 1] - W / 2) < 1e-9)
    mid = bottom & (np.abs(X[:, 0]) < L / 4)
    fit = np.polyfit(X[mid, 0], u[mid, 2], 2)
    kappa = -2.0 * fit[0]                                                         # eps(z) = e0 + k z, and k = -w''
    k_eq, k_tim = bimetal_reference(E1, a1, t, E2, a2, t, dT)
    note(f"curvature {kappa * 1e3:.5f} 1/m; equilibrium of the layers {k_eq * 1e3:.5f}, Timoshenko {k_tim * 1e3:.5f} (differences {abs(kappa / k_eq - 1):.1e}, "
         f"{abs(kappa / k_tim - 1):.1e}); the formula and the equilibrium agree to {abs(k_eq / k_tim - 1):.1e}")
    assert abs(k_eq / k_tim - 1.0) < 1e-12 and abs(kappa / k_eq - 1.0) < 1e-2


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
