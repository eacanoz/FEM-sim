"""Warpage of parts from a STEP (Source/Physics/PartWarpage.py): the closest point on the skins (exact: against all the triangles), the volume
mesh of the solid with the stiffness and the eigenstrain of every layer sampled from the columns of the skins, and the solid solved as a free body.
Exact solutions: a uniform contraction (isotropic, and anisotropic through uniformly oriented fibres) of a free body of any shape, here an open
box with a rib, produces no stress at all; a flat plate whose two skins carry different columns bends as the formula of its whole-thickness profile
says (k = integral eps z dz / integral z^2 dz); the thin walls come out of the cooling colder than the thick ones.

Run from the project root:  python -u Test/test_part_warpage.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Material import material
from Source.Pre_processing.DualDomain import DualDomain
from Source.Physics.PartWarpage import PartWarpage, closest_on_triangles, cool_to_ejection, volume_mesh_from_step
from Source.Physics.Warpage import curvature, full_widths, shrinkage_strain

START = time.perf_counter()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "resultados_vtk")
EM, NUM, EF, NUF = 1.5e9, 0.40, 72e9, 0.22


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def write_step(name, builder):
    import gmsh
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        builder(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.write(path)
    finally:
        gmsh.finalize()
    return path


def box_with_rib(occ):

    """Open box 60 x 40 x 14 mm (the walls centred on the midplane: base 2, walls 1.5) with a rib of 1 mm and 8 mm high along x."""

    Lx, Ly, Lz, w, b = 60.0, 40.0, 14.0, 0.75, 1.0
    outer = occ.addBox(-w, -w, -b, Lx + 2 * w, Ly + 2 * w, Lz + b)
    inner = occ.addBox(w, w, b, Lx - 2 * w, Ly - 2 * w, Lz)
    box, _ = occ.cut([(3, outer)], [(3, inner)])
    rib = occ.addBox(15.0, Ly / 2 - 0.5, b, 30.0, 1.0, 8.0 - b)
    occ.fuse(box, [(3, rib)])


def plate(occ):
    occ.addBox(-30.0, -20.0, -1.0, 60.0, 40.0, 2.0)


def rigid_removed(solid, u):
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


_CASE = {}


def rib_case():
    if 'rib' not in _CASE:
        path = write_step("caja_nervio_test.step", box_with_rib)
        dual = DualDomain.from_step(path, size=3.0, curvature=0, scale=1e-3)
        mesh = volume_mesh_from_step(path, 1.5)
        pw = PartWarpage(dual, mesh).locate()
        _CASE['rib'] = (dual, mesh, pw)
    return _CASE['rib']


def test_closest_point():

    """closest_on_triangles on known cases (above the interior, beyond a vertex, beyond an edge, on a vertex): the exact distances; and the nearest skin triangle
    found for the Gauss points of the box (through the nearest centroids) is the true closest one of all the triangles: distances equal to 1e-12 on 400 points."""

    A, B, C = np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]]), np.array([[0.0, 1, 0]])
    cases = [((0.25, 0.25, 0.5), 0.5), ((-1.0, -1.0, 0.0), np.sqrt(2.0)), ((0.7, 0.7, 0.0), np.sqrt(2) * 0.2), ((1.0, 0.0, 0.0), 0.0), ((2.0, 0.0, 1.0), np.sqrt(2.0))]
    e_unit = max(abs(closest_on_triangles(np.array([p]), A, B, C)[1][0] - d) for p, d in cases)
    dual, mesh, pw = rib_case()
    pts = pw.solid.disc.x_gp.reshape(-1, 3)
    pick = np.random.default_rng(1).choice(len(pts), 400, replace=False)
    corners = dual.xyz[dual.conn[np.flatnonzero(np.isin(dual.face, np.asarray(dual.skins)))]]
    worst = 0.0
    for i in pick:
        w, d = closest_on_triangles(np.repeat(pts[i][None], len(corners), axis=0), corners[:, 0], corners[:, 1], corners[:, 2])
        worst = max(worst, abs(d.min() - pw.distance[i]))
    inside = np.mean(pw.distance <= pw.thickness / 2 * (1 + 1e-6))
    note(f"known cases {e_unit:.1e}; nearest triangle against all of them {worst:.1e}; {len(pts)} Gauss points, {100 * inside:.1f} % within half the wall of a skin; r from {pw.r.min():.2f} to {pw.r.max():.2f}")
    assert e_unit < 1e-14 and worst < 1e-12 and pw.r.min() >= 0.0 and pw.r.max() <= 1.0 and inside > 0.97


def uniform_columns(dual, value, nc=10):
    return np.full((len(dual.xyz), nc), value)


def test_uniform_contraction_is_stress_free():

    """A free body of any shape with a uniform eigenstrain has no stress: the open box with a rib, with every cell at 130 C and no fibres (isotropic
    contraction: u = eps x exactly, to 1e-9 of it after the rigid modes) and with fibres all in the same direction (A = diag(0.7, 0.2, 0.1): a uniform
    anisotropic stiffness and strain, again no stress, to 1e-8 of E eps)."""

    dual, mesh, pw = rib_case()
    pvt = material.from_file('POLYFORT_FPP30GFC_K1079').pvt
    edges = np.linspace(0.0, 1.0, 11)
    T = uniform_columns(dual, 130.0)
    pw.set_material(T, edges, pvt, EM, NUM)
    u = pw.solve()
    eps = float(shrinkage_strain(pvt, 130.0))
    X = pw.solid.disc.node_xy
    exact = rigid_removed(pw.solid, eps * X)
    err_u = np.max(np.abs(u - exact)) / np.max(np.abs(exact))
    err_s = np.max(np.abs(pw.solid.stress())) / (EM * abs(eps))
    A = np.broadcast_to(np.diag([0.7, 0.2, 0.1]), T.shape + (3, 3))
    pw.set_material(T, edges, pvt, EM, NUM, c=0.13, A_cells=A)
    pw.solve()
    err_a = np.max(np.abs(pw.solid.stress())) / (EM * abs(eps))
    note(f"{mesh.getNoN()} nodes, {mesh.getNoE()} tetrahedra; isotropic: displacement {err_u:.1e}, stress {err_s:.1e}; aligned fibres: stress {err_a:.1e} of E eps (eps = {eps * 100:.2f} %)")
    assert err_u < 1e-9 and err_s < 1e-8 and err_a < 1e-8


def test_plate_with_different_skins():

    """The flat plate 60 x 40 x 2 mm of a STEP, with the column of the bottom skin hotter than the top one (core 130 C and 100 C, walls 70 and 40 C, in
    10 cells of the half gap): the curvature of the solid (the deflection of its lower face, fitted to a quadratic) against the formula of the profile
    of the whole thickness (bottom skin reversed, then the top one), 3 %; the mirrored columns give the opposite curvature."""

    path = write_step("placa_test.step", plate)
    dual = DualDomain.from_step(path, size=3.5, curvature=0, scale=1e-3)
    mesh = volume_mesh_from_step(path, 1.5)
    pw = PartWarpage(dual, mesh).locate()
    pvt = material.from_file('POLYFORT_FPP30GFC_K1079').pvt
    edges = 1.0 - (1.0 - np.linspace(0.0, 1.0, 11)) ** 1.6
    zeta = 0.5 * (edges[1:] + edges[:-1])
    hot = 130.0 + (70.0 - 130.0) * zeta ** 2                                                    # core to wall, bottom skin
    cold = 100.0 + (40.0 - 100.0) * zeta ** 2
    out = []
    for lower, upper in ((hot, cold), (cold, hot)):
        T = np.where((dual.xyz[:, 2] < 0)[:, None], lower, upper)                                # the skin of each node
        pw.set_material(T, edges, pvt, EM, NUM)
        u = pw.solve()
        X = pw.solid.disc.node_xy
        face = np.abs(X[:, 2] + 1e-3) < 1e-9
        x, y, w = X[face, 0], X[face, 1], u[face, 2]
        M = np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])
        c = np.linalg.lstsq(M, w, rcond=None)[0]
        k_fe = np.array([-2 * c[3], -2 * c[4]])
        eps_full = shrinkage_strain(pvt, np.concatenate([lower[::-1], upper]))
        widths = full_widths(edges, 2e-3)
        k_exact, _ = curvature(eps_full, widths)
        out.append((k_fe, k_exact))
    (k1, e1), (k2, e2) = out
    note(f"curvature {np.array2string(k1, precision=3)} 1/m against {e1:.3f} ({np.max(np.abs(k1 / e1 - 1)):.1e}); mirrored {np.array2string(k2, precision=3)} against {e2:.3f}; "
         f"{mesh.getNoE()} tetrahedra")
    assert np.max(np.abs(k1 / e1 - 1)) < 0.03 and np.max(np.abs(k2 / e2 - 1)) < 0.03 and abs(e1 + e2) < 1e-9 * abs(e1)


def test_thin_walls_cool_faster():

    """The columns of the box with a rib (melt at 230 C) cooled by their two faces at 50 C until the thickest core is at 130 C: the thin ones (the rib of 1 mm, the
    walls of 1.5 mm) end colder than the base of 2 mm, in proportion to the square of the thickness, and nothing is hotter than 130 C."""

    dual, mesh, pw = rib_case()
    nc = 10
    edges = 1.0 - (1.0 - np.linspace(0.0, 1.0, nc + 1)) ** 1.6
    h = pw.node_thickness()
    T0 = np.full((len(h), nc), 230.0)
    T, t = cool_to_ejection(T0, edges, h, 970.0 * 2000.0, 0.22, 50.0, 130.0, htc=5000.0, dt=0.05)
    core = T[:, 0]
    thin, thick = h < 1.2e-3, h > 1.9e-3
    note(f"cooling {t:.1f} s; core temperature {core[thick].mean():.0f} C in the base (2 mm), {core[~thin & ~thick].mean():.0f} C in the walls (1.5 mm), {core[thin].mean():.0f} C in the rib (1 mm)")
    assert core.max() <= 130.0 + 1e-9 and core[thin].mean() < core[~thin & ~thick].mean() < core[thick].mean() and core[thin].mean() < 80.0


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
