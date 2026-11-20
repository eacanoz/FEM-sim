"""Short-fibre composites (Source/Physics/Micromechanics.py): the Eshelby tensor of the spheroid (its limits, the sphere and the cylinder, and the
reciprocity C S symmetric), Mori-Tanaka against the exact results that it reproduces (the Hashin-Shtrikman bounds for spheres, Hashin for
the axial shear and the transverse shear of aligned cylinders, the rule of mixtures along the fibres), the orientation average against the direct
average of a discrete set of orientations (exact with their own A and A4), the shrinkage of the composite (Rosen-Hashin) and, in the plate of
the Warpage module, the curvatures of a laminate whose fibres change direction across the thickness against the classical laminate theory.

Run from the project root:  python -u Test/test_micromechanics.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Physics.FiberOrientation import closure_hybrid
from Source.Physics.Micromechanics import (isotropic_shrinkage_coefficients, oriented_materials, engineering_constants, eshelby_spheroid, isotropic4, mori_tanaka_ud, orientation_average, oriented_material,
                                           rotate4, shrinkage_ud, to_voigt)
from Source.Material import material
from Source.Physics.FiberOrientation import FolgarTucker, velocity_gradient_shear
from Source.Physics.Warpage import (PlateWarpage, cool_columns, fiber_layers, full_widths, laminate_response, mirror, mirror_orientation,
                                    shrinkage_strain, fibre_volume_fraction)

START = time.perf_counter()
EM, NUM, EF, NUF = 1.5e9, 0.40, 72e9, 0.22                      # polypropylene and glass
KM, GM = EM / (3 * (1 - 2 * NUM)), EM / (2 * (1 + NUM))
KF, GF = EF / (3 * (1 - 2 * NUF)), EF / (2 * (1 + NUF))


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def test_eshelby():

    """The Eshelby tensor (nu = 0.4): the sphere (S1111 = (7 - 5 nu) / (15 (1 - nu)), S1122 = (5 nu - 1) / (15 (1 - nu)), S1212 = (4 - 5 nu) / (15 (1 - nu))),
    the infinite cylinder (aspect 1e5: S1111 = 0, S2222 = (5 - 4 nu) / (8 (1 - nu)), S2233 = (4 nu - 1) / (8 (1 - nu)), S2211 = nu / (2 (1 - nu)),
    S1212 = 1/4, S2323 = (3 - 4 nu) / (8 (1 - nu))), the relation S2222 - S2233 = 2 S2323 of the transverse isotropy and the reciprocity of C S
    (symmetric under (ij) <-> (kl)) for aspects 0.2, 3 and 20."""

    nu = NUM
    sphere = eshelby_spheroid(nu, 1.0)
    cyl = eshelby_spheroid(nu, 1e5)
    e_sphere = max(abs(sphere[0, 0, 0, 0] - (7 - 5 * nu) / (15 * (1 - nu))), abs(sphere[0, 0, 1, 1] - (5 * nu - 1) / (15 * (1 - nu))),
                   abs(sphere[0, 1, 0, 1] - (4 - 5 * nu) / (15 * (1 - nu))))
    e_cyl = max(abs(cyl[0, 0, 0, 0]), abs(cyl[1, 1, 1, 1] - (5 - 4 * nu) / (8 * (1 - nu))), abs(cyl[1, 1, 2, 2] - (4 * nu - 1) / (8 * (1 - nu))),
                abs(cyl[1, 1, 0, 0] - nu / (2 * (1 - nu))), abs(cyl[0, 1, 0, 1] - 0.25), abs(cyl[1, 2, 1, 2] - (3 - 4 * nu) / (8 * (1 - nu))))
    worst_rel, worst_iso = 0.0, 0.0
    Cm = isotropic4(EM, nu)
    for a in (0.2, 3.0, 20.0):
        S = eshelby_spheroid(nu, a)
        CS = np.einsum('ijpq,pqkl->ijkl', Cm, S)
        worst_rel = max(worst_rel, np.max(np.abs(CS - np.einsum('klij->ijkl', CS))) / np.max(np.abs(CS)))
        worst_iso = max(worst_iso, abs(S[1, 1, 1, 1] - S[1, 1, 2, 2] - 2 * S[1, 2, 1, 2]))
    note(f"sphere {e_sphere:.1e}; cylinder {e_cyl:.1e}; reciprocity {worst_rel:.1e}; transverse isotropy {worst_iso:.1e}")
    assert e_sphere < 1e-14 and e_cyl < 1e-8 and worst_rel < 1e-14 and worst_iso < 1e-14


def test_mori_tanaka_exact_cases():

    """Mori-Tanaka against what it reproduces exactly: spheres (aspect 1) give the Hashin-Shtrikman lower bounds of K and G (1e-12, for c = 0.13 and
    0.4); c = 0 and c = 1 give the matrix and the fibre; aligned cylinders (aspect 1e5) give Hashin's axial shear modulus, the transverse shear
    modulus and the plane-strain bulk modulus of the Hashin-Shtrikman bounds (1e-6), and E1 within 1e-3 of the rule of mixtures; E1 grows with the aspect ratio."""

    out = []
    for c in (0.13, 0.4):
        CV = to_voigt(mori_tanaka_ud(EM, NUM, EF, NUF, c, 1.0))
        K = (CV[0, 0] + CV[1, 1] + CV[2, 2] + 2 * (CV[0, 1] + CV[0, 2] + CV[1, 2])) / 9.0
        Khs = KM + c * (KF - KM) * (3 * KM + 4 * GM) / (3 * KM + 4 * GM + 3 * (1 - c) * (KF - KM))
        Ghs = GM + c / (1 / (GF - GM) + 6 * (KM + 2 * GM) * (1 - c) / (5 * GM * (3 * KM + 4 * GM)))
        out.append(max(abs(K / Khs - 1), abs(CV[3, 3] / Ghs - 1)))
    e_hs = max(out)
    e_ends = max(np.max(np.abs(mori_tanaka_ud(EM, NUM, EF, NUF, 0.0, 10.0) - isotropic4(EM, NUM))) / EM,
                 np.max(np.abs(mori_tanaka_ud(EM, NUM, EF, NUF, 1.0, 10.0) - isotropic4(EF, NUF))) / EF)
    c = 0.13
    C = mori_tanaka_ud(EM, NUM, EF, NUF, c, 1e5)
    CV = to_voigt(C)
    G12_hashin = GM * (GF * (1 + c) + GM * (1 - c)) / (GF * (1 - c) + GM * (1 + c))
    k_m = KM + GM / 3                                                           # plane-strain bulk modulus of the matrix
    G23_hs = GM + c / (1 / (GF - GM) + (k_m + 2 * GM) * (1 - c) / (2 * GM * (k_m + GM)))
    kT_hs = (KM + GM / 3) + c / (1 / ((KF + GF / 3) - (KM + GM / 3)) + (1 - c) / (KM + 4 * GM / 3))
    e_cyl = max(abs(CV[3, 3] / G12_hashin - 1), abs((CV[1, 1] - CV[1, 2]) / 2 / G23_hs - 1), abs((CV[1, 1] + CV[1, 2]) / 2 / kT_hs - 1))
    E1 = engineering_constants(C)['E1']
    e_rule = abs(E1 / (c * EF + (1 - c) * EM) - 1)
    E1_r = [engineering_constants(mori_tanaka_ud(EM, NUM, EF, NUF, c, r))['E1'] for r in (2, 5, 10, 20, 50, 200)]
    note(f"spheres against Hashin-Shtrikman {e_hs:.1e}; c = 0 and 1 {e_ends:.1e}; cylinders against Hashin {e_cyl:.1e}; E1 {E1 / 1e9:.3f} GPa against the rule of mixtures "
         f"{(c * EF + (1 - c) * EM) / 1e9:.3f} ({e_rule:.1e}); E1 (r = 2, 5, 10, 20, 50, 200) = {np.array2string(np.array(E1_r) / 1e9, precision=2)} GPa")
    assert e_hs < 1e-12 and e_ends < 1e-12 and e_cyl < 1e-6 and e_rule < 1e-3 and np.all(np.diff(E1_r) > 0)


def discrete(orientations, weights):

    """The moments A, A4 of a set of unit vectors with weights, and the direct average of the stiffness of fibres along each of them."""

    p = np.asarray(orientations, dtype=float)
    p = p / np.linalg.norm(p, axis=1, keepdims=True)
    w = np.asarray(weights, dtype=float) / np.sum(weights)
    A = np.einsum('n,ni,nj->ij', w, p, p)
    A4 = np.einsum('n,ni,nj,nk,nl->ijkl', w, p, p, p, p)
    return p, w, A, A4


def frame(p):

    """A rotation matrix whose first column is p."""

    a = np.array([1.0, 0, 0]) if abs(p[0]) < 0.9 else np.array([0, 1.0, 0])
    e2 = np.cross(p, a); e2 /= np.linalg.norm(e2)
    return np.column_stack([p, e2, np.cross(p, e2)])


def test_orientation_average():

    """A set of 7 random orientations with random weights: the direct average of the stiffness of the fibres along each, against the formula with
    their own A and A4 (1e-12 of the stiffness); the 6 axes of the icosahedron (an isotropic distribution up to the fourth order) give an isotropic
    tensor, equal to the formula with the hybrid closure of A = I/3 (1e-12); all the fibres along one direction give that stiffness rotated, with the hybrid
    closure (exact for A = p p); and for a partly aligned state the hybrid closure errs by what is printed."""

    C = mori_tanaka_ud(EM, NUM, EF, NUF, 0.13, 20.0)
    rng = np.random.default_rng(4)
    p, w, A, A4 = discrete(rng.normal(size=(7, 3)), rng.uniform(0.2, 1.0, 7))
    direct = sum(wi * rotate4(C, frame(pi)) for pi, wi in zip(p, w))
    e_exact = np.max(np.abs(orientation_average(C, A, A4) - direct)) / np.max(np.abs(direct))
    phi = (1 + np.sqrt(5)) / 2
    ico = [(0, 1, phi), (0, 1, -phi), (1, phi, 0), (1, -phi, 0), (phi, 0, 1), (-phi, 0, 1)]
    p, w, A_i, A4_i = discrete(ico, np.ones(6))
    direct_iso = sum(wi * rotate4(C, frame(pi)) for pi, wi in zip(p, w))
    hybrid_iso = orientation_average(C, np.eye(3) / 3, closure_hybrid(np.eye(3) / 3))
    e_iso = np.max(np.abs(hybrid_iso - direct_iso)) / np.max(np.abs(direct_iso))
    e_moments = max(np.max(np.abs(A_i - np.eye(3) / 3)), np.max(np.abs(A4_i - closure_hybrid(np.eye(3) / 3))))
    q = np.array([0.3, -0.5, 0.8]); q /= np.linalg.norm(q)
    one = orientation_average(C, np.outer(q, q), closure_hybrid(np.outer(q, q)))
    e_aligned = np.max(np.abs(one - rotate4(C, frame(q)))) / np.max(np.abs(C))
    p, w, A, A4 = discrete([(1, 0.2, 0), (1, -0.3, 0.1), (0.8, 0.5, 0.0), (1, 0, 0.2), (0.9, -0.2, -0.2)], [1, 1, 1, 1, 1])
    direct = sum(wi * rotate4(C, frame(pi)) for pi, wi in zip(p, w))
    e_closure = np.max(np.abs(orientation_average(C, A, closure_hybrid(A)) - direct)) / np.max(np.abs(direct))
    note(f"discrete set {e_exact:.1e}; isotropic {e_iso:.1e} (moments {e_moments:.1e}); aligned {e_aligned:.1e}; hybrid closure of a partly aligned state "
         f"(lambda_max {np.linalg.eigvalsh(A)[-1]:.2f}) {e_closure:.1e}")
    assert e_exact < 1e-12 and e_iso < 1e-12 and e_moments < 1e-12 and e_aligned < 1e-12 and e_closure < 0.05


def test_shrinkage():

    """The shrinkage of the composite (matrix -2 %, glass -0.05 %): along aligned long fibres it is that of the rule of mixtures of the stiffness-weighted
    strains (Schapery: 1e-3 with equal Poisson ratios, where it is exact, and within 5 % with those of polypropylene and glass) and across them it is larger in magnitude; for equal strains of the two phases the composite has that strain
    whatever the fibres (1e-14); the isotropic state gives an isotropic eigenstrain between the two phases; the stress of the oriented eigenstrain is the average of the
    thermal stresses of the unidirectional composite (1e-12)."""

    c, em, ef = 0.13, -0.02, -0.0005
    e_L, e_T = shrinkage_ud(EM, NUM, EF, NUF, c, 1e5, em, ef)
    schapery = (ef * EF * c + em * EM * (1 - c)) / (EF * c + EM * (1 - c))
    e_L_equal_nu = shrinkage_ud(EM, 0.3, EF, 0.3, c, 1e5, em, ef)[0]                     # no Poisson coupling: the rule of mixtures is exact
    e_eq = max(abs(shrinkage_ud(EM, NUM, EF, NUF, c, r, -0.01, -0.01)[k] + 0.01) for r in (1.0, 5.0, 40.0) for k in (0, 1))
    Ci, ei = oriented_material(EM, NUM, EF, NUF, c, 20.0, em, ef, np.eye(3) / 3, closure_hybrid(np.eye(3) / 3))
    p, w, A, A4 = discrete([(1, 0.2, 0), (1, -0.3, 0.1), (0.8, 0.5, 0.0)], [1, 1, 1])
    Co, eo = oriented_material(EM, NUM, EF, NUF, c, 20.0, em, ef, A, A4)
    C_ud = mori_tanaka_ud(EM, NUM, EF, NUF, c, 20.0)
    l, t = shrinkage_ud(EM, NUM, EF, NUF, c, 20.0, em, ef)
    beta_direct = sum(wi * np.einsum('ijkl,kl->ij', rotate4(C_ud, frame(pi)), (lambda R: R @ np.diag([l, t, t]) @ R.T)(frame(pi))) for pi, wi in zip(p, w))
    s = np.array([Co[0, 0] * eo[0] + Co[0, 1] * eo[1] + Co[0, 2] * eo[2] + Co[0, 3] * eo[3] + Co[0, 4] * eo[4] + Co[0, 5] * eo[5],
                  Co[3, 0] * eo[0] + Co[3, 1] * eo[1] + Co[3, 2] * eo[2] + Co[3, 3] * eo[3] + Co[3, 4] * eo[4] + Co[3, 5] * eo[5]])
    e_beta = max(abs(s[0] - beta_direct[0, 0]), abs(s[1] - beta_direct[0, 1])) / np.max(np.abs(beta_direct))
    note(f"aligned long fibres: e_L {e_L * 100:.4f} % (Schapery {schapery * 100:.4f}; with equal Poisson ratios {e_L_equal_nu * 100:.4f}), e_T {e_T * 100:.3f} %; equal strains {e_eq:.1e}; isotropic state "
         f"{np.array2string(ei[:3] * 100, precision=4)} %; thermal stress of the average {e_beta:.1e}")
    assert abs(e_L_equal_nu / schapery - 1) < 1e-3 and abs(e_L / schapery - 1) < 0.05 and abs(e_T) > abs(e_L) and e_eq < 1e-14
    assert np.ptp(ei[:3]) < 1e-12 and em < ei[0] < ef and np.max(np.abs(ei[3:])) < 1e-12 and e_beta < 1e-12


def layer_set(widths, a_skin, a_core, em_of_z):

    """C, eps* per layer of a plate whose skin layers (the outer fifth of each side) have the orientation tensor a_skin and the core a_core, with the
    matrix strain em_of_z(z)."""

    z = np.cumsum(widths) - 0.5 * widths - 0.5 * widths.sum()
    h = widths.sum()
    Cs, es = [], []
    for zj in z:
        A = a_skin if abs(zj) > 0.3 * h else a_core
        C, e = oriented_material(EM, NUM, EF, NUF, 0.13, 20.0, em_of_z(zj), -0.0005, A, closure_hybrid(A))
        Cs.append(C); es.append(e)
    return np.array(Cs), np.array(es)


def test_laminate_plate():

    """A plate 60 x 40 x 2 mm of hex27 (24 layers) whose fibres lie along x in the skins (A = diag(0.8, 0.15, 0.05)) and along y in the core
    (diag(0.2, 0.7, 0.1)), with a matrix strain that is larger in the core than at the faces: the three curvatures of the solid against
    the classical laminate theory (1 %), the plate bends differently in x and in y (the anisotropy), and with isotropic fibres (A = I/3) it
    bends equally in the two directions and does not twist."""

    e = np.linspace(0.0, 1.0, 13)
    e = 1.0 - (1.0 - e) ** 1.6
    widths = full_widths(e, 2e-3)
    em = lambda z: -0.02 + 0.006 * (1 - (z / 1e-3) ** 2) - 0.003 * (z / 1e-3)                # asymmetric: one face hotter than the other
    out = {}
    for name, a_skin, a_core in (('anisotropic', np.diag([0.8, 0.15, 0.05]), np.diag([0.2, 0.7, 0.1])),
                                 ('isotropic', np.eye(3) / 3, np.eye(3) / 3)):
        Cs, es = layer_set(widths, a_skin, a_core, em)
        plate = PlateWarpage(60e-3, 40e-3, widths)
        plate.set_layers(Cs, es)
        plate.solve()
        k_fe = plate.curvatures()
        e0, k_clt = laminate_response(Cs, es, widths)
        out[name] = (k_fe, k_clt, e0)
    (kfa, kca, e0a), (kfi, kci, e0i) = out['anisotropic'], out['isotropic']
    err = np.max(np.abs(kfa - kca)) / np.max(np.abs(kca))
    err_i = np.max(np.abs(kfi - kci)) / np.max(np.abs(kci))
    note(f"anisotropic: k_FE = {np.array2string(kfa, precision=3)} 1/m, laminate theory {np.array2string(kca, precision=3)} ({err:.1e}); isotropic: {np.array2string(kfi, precision=3)} "
         f"({err_i:.1e}); mean strains {np.array2string(e0a[:2] * 100, precision=3)} % against {np.array2string(e0i[:2] * 100, precision=3)} %")
    assert err < 1e-2 and err_i < 1e-2 and abs(kfa[0] / kfa[1] - 1.0) > 0.05 and abs(kfi[0] / kfi[1] - 1.0) < 1e-3 and abs(kfi[2]) < 1e-3 * abs(kfi[0])


def test_whole_chain_with_fibres():

    """The chain with the fibres: the half-gap orientation of a simple shear (gamma_dot proportional to the distance to the midplane, 20 units of strain at
    the wall, r = 20, C_I = 0.01, from the isotropic state; the core is barely sheared) mirrored to the whole thickness, the temperature of
    a melt at 230 C cooled between mold halves at 60 C (equal: no thermal asymmetry) until its core is at 130 C, the PVT strain of the polymer as the strain of the
    matrix, the plate as a solid: the curvatures of the solid against the laminate theory (1 %); a plate with the fibres has less mean contraction along the flow
    than across it (glass does not shrink), while with isotropic fibres it contracts equally; and with the halves at 40 and 80 C the plate warps on both
    models, differently (the fibres change its stiffness and its contraction)."""

    pvt = material.from_file('POLYFORT_FPP30GFC_K1079').pvt
    model = FolgarTucker(20.0, 0.01, max_strain=0.2)
    zeta = (np.arange(12) + 0.5) / 12
    shear = velocity_gradient_shear(np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), 20.0 * zeta)
    A_half = model.advance(np.tile(np.eye(3) / 3, (12, 1, 1)), shear, 1.0)
    A_full = mirror_orientation(A_half)
    e = 1.0 - (1.0 - np.linspace(0.0, 1.0, 13)) ** 1.6
    widths = full_widths(e, 2e-3)
    results = {}
    for Ta, Tb in ((60.0, 60.0), (40.0, 80.0)):
        T = mirror(np.full((1, 12), 230.0))
        T, _ = cool_columns(T, widths, 970.0 * 2000.0, 0.22, Ta, Tb, htc_a=3000.0, htc_b=3000.0, dt=0.05, until=lambda c: c[0, 11:13].max() <= 130.0)
        eps_m = shrinkage_strain(pvt, T[0])
        for name, A in (('fibres', A_full), ('isotropic', np.tile(np.eye(3) / 3, (24, 1, 1)))):
            Cs, es = fiber_layers(A, eps_m, EM, NUM, EF, NUF, 0.13, 20.0)
            plate = PlateWarpage(60e-3, 40e-3, widths)
            plate.set_layers(Cs, es)
            plate.solve()
            e0, k_clt = laminate_response(Cs, es, widths)
            results[(Ta, Tb, name)] = (plate.curvatures(), k_clt, e0)
    note("; ".join(f"{a:.0f}/{b:.0f} C {n}: k {np.array2string(r[0][:2], precision=3)} 1/m (theory {np.array2string(r[1][:2], precision=3)}), mean strain "
                   f"{np.array2string(r[2][:2] * 100, precision=3)} %" for (a, b, n), r in results.items()))
    for r in results.values():
        assert np.max(np.abs(r[0] - r[1])) <= 1e-2 * np.max(np.abs(r[1])) + 5e-4
    equal_f, equal_i = results[(60.0, 60.0, 'fibres')], results[(60.0, 60.0, 'isotropic')]
    assert equal_f[2][0] > equal_f[2][1] and abs(equal_i[2][0] - equal_i[2][1]) < 1e-12              # the flow direction contracts less
    hot_f, hot_i = results[(40.0, 80.0, 'fibres')], results[(40.0, 80.0, 'isotropic')]
    assert np.all(np.abs(hot_f[0][:2]) > 0) and np.max(np.abs(hot_f[0] - hot_i[0])) > 0.01 * np.max(np.abs(hot_i[0]))


def test_matrix_strain_from_the_composite_pvt():

    """The PVT law of the library is that of the filled grade (POLYFORT: 30 % of glass by weight): the strain of the matrix that, by this model with random fibres,
    gives the contraction that the law measures (eps_m = (eps_c - b eps_f) / a) reproduces it to round-off at every temperature (a + b = 1, a = share of the matrix that the
    composite keeps); the matrix contracts more than the composite (the glass does not), the volume fraction from the mass fraction is that of a polypropylene of 913 kg/m3,
    and with the fibres aligned the composite contracts less along them and more across them than the law says."""

    pvt = material.from_file('POLYFORT_FPP30GFC_K1079').pvt
    c = fibre_volume_fraction(pvt, 0.30)
    a, b = isotropic_shrinkage_coefficients(EM, NUM, EF, NUF, c, 20.0)
    T = np.array([40.0, 80.0, 130.0, 180.0, 230.0])
    eps_c = shrinkage_strain(pvt, T)
    eps_f = 5e-6 * (25.0 - T)
    eps_m = (eps_c - b * eps_f) / a
    A = np.broadcast_to(np.eye(3) / 3, (len(T), 3, 3))
    _, e_iso = oriented_materials(EM, NUM, EF, NUF, c, 20.0, eps_m, eps_f, A)
    err = np.max(np.abs(e_iso[:, :3] - eps_c[:, None])) / np.max(np.abs(eps_c))
    rho_m = 1.0 / ((float(pvt.specific_volume(1e5, 25.0)) - 0.30 / 2550.0) / 0.70)
    Aal = np.broadcast_to(np.diag([0.9, 0.07, 0.03]), (len(T), 3, 3))
    _, e_al = oriented_materials(EM, NUM, EF, NUF, c, 20.0, eps_m, eps_f, Aal)
    note(f"c = {c:.4f}; a = {a:.4f}, b = {b:.4f}; composite {eps_c[-1] * 100:.2f} %, matrix {eps_m[-1] * 100:.2f} % at 230 C (volume {100 * (1 - (1 + eps_m[-1]) ** 3):.1f} % against "
         f"{100 * (1 - (1 + eps_c[-1]) ** 3):.1f} %); random fibres reproduce the law to {err:.1e}; matrix density {rho_m:.0f} kg/m3; aligned fibres: along {e_al[-1, 0] * 100:.2f} %, across {e_al[-1, 1] * 100:.2f} %")
    assert abs(a + b - 1.0) < 1e-12 and err < 1e-12 and np.all(np.abs(eps_m) > np.abs(eps_c)) and 0.12 < c < 0.15 and 880 < rho_m < 940
    assert np.all(np.abs(e_al[:, 0]) < np.abs(eps_c)) and np.all(np.abs(e_al[:, 1]) > np.abs(eps_c))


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
