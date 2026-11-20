# Short-fibre composites: the stiffness and the shrinkage of the material at a point from its fibres and their orientation, for the warpage.
#
#  1. A unidirectional composite of aligned spheroidal fibres (aspect ratio r = length / diameter, volume fraction c) in an isotropic matrix:
#     Mori-Tanaka with the Eshelby tensor of the spheroid (the closed form of Tandon and Weng), in the form of Benveniste,
#         C = C_m + c (C_f - C_m) T [(1 - c) I + c T]^-1,   T = [I + S C_m^-1 (C_f - C_m)]^-1,
#     transversely isotropic about the fibre axis (axis 1 of its Voigt matrix).
#  2. Its orientation average with the tensors of orientation A and A4 = <p p p p> (the closure of FiberOrientation): the transversely isotropic
#     tensor is  B1 p p p p + B2 (p p d + d p p) + B3 (p d p d, four terms) + B4 d d + B5 (d d, two terms)  with the B's from its components
#     (Advani and Tucker 1987), whose average only needs A and A4.
#  3. The shrinkage of the composite: the matrix contracts by its own strain and the glass hardly at all; for the unidirectional composite
#     eps*_c = eps_m + (S_c - S_m) (S_f - S_m)^-1 (eps_f - eps_m) (Rosen and Hashin 1970, exact for two phases), and for the oriented material the
#     average of the thermal stress tensors C eps* over the orientations divided by the averaged stiffness.
# Fourth-order tensors are numpy arrays (3, 3, 3, 3); the Voigt matrices (xx, yy, zz, xy, xz, yz, engineering shears) are those of
# Source/Physics/Elasticity.py, which gets from here the stiffness and the eigenstrain per layer of a plate. SI units.

import numpy as np

_I3 = np.eye(3)
_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))                       # Voigt order
_SQ = np.array([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0)])       # Mandel factors


def isotropic4(E, nu):

    """The stiffness tensor C_ijkl of an isotropic material."""

    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return (lam * np.einsum('ij,kl->ijkl', _I3, _I3) + mu * (np.einsum('ik,jl->ijkl', _I3, _I3) + np.einsum('il,jk->ijkl', _I3, _I3)))


def identity4():
    return 0.5 * (np.einsum('ik,jl->ijkl', _I3, _I3) + np.einsum('il,jk->ijkl', _I3, _I3))


_PI, _PJ = np.array([p[0] for p in _PAIRS]), np.array([p[1] for p in _PAIRS])


def to_mandel(T):

    """The 6 x 6 of a tensor with the minor symmetries in the orthonormal (Mandel) basis, where the double contraction is the matrix product (T may have
    leading batch dimensions: (..., 3, 3, 3, 3) gives (..., 6, 6))."""

    T = np.asarray(T)
    return _SQ[:, None] * _SQ[None, :] * T[..., _PI[:, None], _PJ[:, None], _PI[None, :], _PJ[None, :]]


def from_mandel(M):
    T = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(_PAIRS):
        for b, (k, l) in enumerate(_PAIRS):
            v = M[a, b] / (_SQ[a] * _SQ[b])
            for (p, q) in {(i, j), (j, i)}:
                for (r, s) in {(k, l), (l, k)}:
                    T[p, q, r, s] = v
    return T


def to_voigt(C):

    """The stiffness 6 x 6 (engineering shears) of a stiffness tensor: C_V[a, b] = C_ijkl of the representative pairs."""

    C = np.asarray(C)
    return C[..., _PI[:, None], _PJ[:, None], _PI[None, :], _PJ[None, :]]


def from_voigt(CV):
    T = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(_PAIRS):
        for b, (k, l) in enumerate(_PAIRS):
            for (p, q) in {(i, j), (j, i)}:
                for (r, s) in {(k, l), (l, k)}:
                    T[p, q, r, s] = CV[a, b]
    return T


def strain_to_voigt(e):

    """A symmetric strain tensor (3, 3) as the Voigt vector with engineering shears."""

    return np.array([e[0, 0], e[1, 1], e[2, 2], 2.0 * e[0, 1], 2.0 * e[0, 2], 2.0 * e[1, 2]])


def eshelby_spheroid(nu, aspect):

    """The Eshelby tensor S_ijkl of a spheroidal inclusion (axis 1, semi-axes a1 / a2 = aspect) in an isotropic matrix of Poisson ratio nu (Tandon and
    Weng 1984; a sphere for aspect = 1, an oblate spheroid for aspect < 1 through the same expressions)."""

    a = float(aspect)
    if abs(a - 1.0) < 1e-6:                                                      # the sphere
        s1 = (7.0 - 5.0 * nu) / (15.0 * (1.0 - nu))
        s2 = (5.0 * nu - 1.0) / (15.0 * (1.0 - nu))
        s3 = (4.0 - 5.0 * nu) / (15.0 * (1.0 - nu))
        S1111 = S2222 = S3333 = s1
        S1122 = S1133 = S2211 = S3311 = S2233 = S3322 = s2
        S1212 = S1313 = S2323 = s3
    else:
        a2 = a * a
        if a > 1.0:
            g = a / (a2 - 1.0) ** 1.5 * (a * np.sqrt(a2 - 1.0) - np.arccosh(a))
        else:
            g = a / (1.0 - a2) ** 1.5 * (np.arccos(a) - a * np.sqrt(1.0 - a2))
        n = nu
        S1111 = 1.0 / (2 * (1 - n)) * (1 - 2 * n + (3 * a2 - 1) / (a2 - 1) - (1 - 2 * n + 3 * a2 / (a2 - 1)) * g)
        S2222 = S3333 = 3.0 / (8 * (1 - n)) * a2 / (a2 - 1) + 1.0 / (4 * (1 - n)) * (1 - 2 * n - 9.0 / (4 * (a2 - 1))) * g
        S2233 = S3322 = 1.0 / (4 * (1 - n)) * (a2 / (2 * (a2 - 1)) - (1 - 2 * n + 3.0 / (4 * (a2 - 1))) * g)
        S2211 = S3311 = -1.0 / (2 * (1 - n)) * a2 / (a2 - 1) + 1.0 / (4 * (1 - n)) * (3 * a2 / (a2 - 1) - (1 - 2 * n)) * g
        S1122 = S1133 = -1.0 / (2 * (1 - n)) * (1 - 2 * n + 1.0 / (a2 - 1)) + 1.0 / (2 * (1 - n)) * (1.5 / (a2 - 1) + 1 - 2 * n) * g
        S1212 = S1313 = 1.0 / (4 * (1 - n)) * (1 - 2 * n - (a2 + 1) / (a2 - 1) - 0.5 * (1 - 2 * n - 3 * (a2 + 1) / (a2 - 1)) * g)
        S2323 = 1.0 / (4 * (1 - n)) * (a2 / (2 * (a2 - 1)) + (1 - 2 * n - 3.0 / (4 * (a2 - 1))) * g)
    S = np.zeros((3, 3, 3, 3))

    def put(i, j, k, l, v):
        for (p, q) in {(i, j), (j, i)}:
            for (r, s) in {(k, l), (l, k)}:
                S[p, q, r, s] = v

    for (i, j, k, l), v in (((0, 0, 0, 0), S1111), ((1, 1, 1, 1), S2222), ((2, 2, 2, 2), S3333), ((0, 0, 1, 1), S1122), ((0, 0, 2, 2), S1133),
                            ((1, 1, 0, 0), S2211), ((2, 2, 0, 0), S3311), ((1, 1, 2, 2), S2233), ((2, 2, 1, 1), S3322),
                            ((0, 1, 0, 1), S1212), ((0, 2, 0, 2), S1313), ((1, 2, 1, 2), S2323)):
        put(i, j, k, l, v)
    return S


def mori_tanaka_ud(E_m, nu_m, E_f, nu_f, c, aspect):

    """The stiffness tensor (3, 3, 3, 3) of the unidirectional composite (fibres along axis 1) by Mori-Tanaka."""

    Cm, Cf = isotropic4(E_m, nu_m), isotropic4(E_f, nu_f)
    Mm, Mf = to_mandel(Cm), to_mandel(Cf)
    S = to_mandel(eshelby_spheroid(nu_m, aspect))
    I6 = np.eye(6)
    T = np.linalg.inv(I6 + S @ np.linalg.inv(Mm) @ (Mf - Mm))
    Mc = Mm + c * (Mf - Mm) @ T @ np.linalg.inv((1.0 - c) * I6 + c * T)
    return from_mandel(0.5 * (Mc + Mc.T))


def engineering_constants(C):

    """E1, E2, nu12, nu23, G12, G23 of a transversely isotropic stiffness tensor (axis 1)."""

    S = np.linalg.inv(to_voigt(C))
    return dict(E1=1.0 / S[0, 0], E2=1.0 / S[1, 1], nu12=-S[1, 0] / S[0, 0], nu23=-S[2, 1] / S[1, 1], G12=1.0 / S[3, 3], G23=1.0 / S[5, 5])


def orientation_average(C_ud, A, A4):

    """The stiffness tensor of a material whose fibres have the second-order tensor A and the fourth-order one A4: the average over the orientations of
    the transversely isotropic C_ud (axis 1), exact when A and A4 are the moments of the distribution."""

    d = _I3
    A, A4 = np.asarray(A, dtype=float), np.asarray(A4, dtype=float)
    C11, C22, C12, C23, C66 = C_ud[0, 0, 0, 0], C_ud[1, 1, 1, 1], C_ud[0, 0, 1, 1], C_ud[1, 1, 2, 2], C_ud[0, 1, 0, 1]
    B1, B2, B3, B4, B5 = C11 + C22 - 2 * C12 - 4 * C66, C12 - C23, C66 + (C23 - C22) / 2, C23, (C22 - C23) / 2
    return (B1 * A4 + B2 * (np.einsum('...ij,kl->...ijkl', A, d) + np.einsum('ij,...kl->...ijkl', d, A))
            + B3 * (np.einsum('...ik,jl->...ijkl', A, d) + np.einsum('...il,jk->...ijkl', A, d) + np.einsum('...jl,ik->...ijkl', A, d)
                    + np.einsum('...jk,il->...ijkl', A, d))
            + B4 * np.einsum('ij,kl->ijkl', d, d) + B5 * (np.einsum('ik,jl->ijkl', d, d) + np.einsum('il,jk->ijkl', d, d)))


def rotate4(C, R):

    """The tensor C_ijkl with the fibre axis taken from axis 1 to the direction R[:, 0] (R a rotation matrix): the stiffness of a fibre along p."""

    return np.einsum('ia,jb,kc,ld,abcd->ijkl', R, R, R, R, C)


def shrinkage_ud(E_m, nu_m, E_f, nu_f, c, aspect, eps_m, eps_f=0.0):

    """The eigenstrain of the unidirectional composite (Rosen-Hashin): (e_L, e_T) along the fibre and across it, from the isotropic strains of the matrix and of the
    fibre (a contraction is negative)."""

    Cc = mori_tanaka_ud(E_m, nu_m, E_f, nu_f, c, aspect)
    Sc, Sm, Sf = (np.linalg.inv(to_mandel(X)) for X in (Cc, isotropic4(E_m, nu_m), isotropic4(E_f, nu_f)))
    one = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    e = eps_m * one + (Sc - Sm) @ np.linalg.solve(Sf - Sm, (eps_f - eps_m) * one)
    return float(e[0]), float(e[1])


def oriented_material(E_m, nu_m, E_f, nu_f, c, aspect, eps_m, eps_f, A, A4):

    """The stiffness (6, 6 Voigt) and the eigenstrain (6, Voigt with engineering shears) of the material with fibres of orientation A, A4: the stiffness
    of the orientation average, the eigenstrain such that its stress C eps* is the average of the thermal stresses of the orientations."""

    C_ud = mori_tanaka_ud(E_m, nu_m, E_f, nu_f, c, aspect)
    e_L, e_T = shrinkage_ud(E_m, nu_m, E_f, nu_f, c, aspect, eps_m, eps_f)
    e_ud = np.diag([e_L, e_T, e_T])
    beta = np.einsum('ijkl,kl->ij', C_ud, e_ud)                                  # the thermal stress of the unidirectional composite
    beta_mean = beta[1, 1] * _I3 + (beta[0, 0] - beta[1, 1]) * A
    C_bar = orientation_average(C_ud, A, A4)
    e_bar = np.linalg.solve(to_mandel(C_bar), np.array([beta_mean[i, j] * _SQ[a] for a, (i, j) in enumerate(_PAIRS)]))
    e = np.zeros((3, 3))
    for a, (i, j) in enumerate(_PAIRS):
        e[i, j] = e[j, i] = e_bar[a] / _SQ[a]
    return to_voigt(C_bar), strain_to_voigt(e)


def oriented_materials(E_m, nu_m, E_f, nu_f, c, aspect, eps_m, eps_f, A, closure=None):

    """oriented_material for many points at once: the orientation tensors A (..., 3, 3) and the matrix strains eps_m (...), the same fibre. Returns the
    stiffness (..., 6, 6) and the eigenstrain (..., 6) (Voigt, engineering shears). The unidirectional composite is computed once (its eigenstrain is
    linear in the strains of the two phases)."""

    from Source.Physics.FiberOrientation import closure_hybrid
    closure = closure_hybrid if closure is None else closure
    A = np.asarray(A, dtype=float)
    eps_m = np.asarray(eps_m, dtype=float)
    C_ud = mori_tanaka_ud(E_m, nu_m, E_f, nu_f, c, aspect)
    uL, uT = shrinkage_ud(E_m, nu_m, E_f, nu_f, c, aspect, 1.0, 0.0)
    vL, vT = shrinkage_ud(E_m, nu_m, E_f, nu_f, c, aspect, 0.0, 1.0)
    e_L, e_T = eps_m * uL + eps_f * vL, eps_m * uT + eps_f * vT
    b_L = C_ud[0, 0, 0, 0] * e_L + (C_ud[0, 0, 1, 1] + C_ud[0, 0, 2, 2]) * e_T
    b_T = C_ud[1, 1, 0, 0] * e_L + (C_ud[1, 1, 1, 1] + C_ud[1, 1, 2, 2]) * e_T
    beta = b_T[..., None, None] * _I3 + (b_L - b_T)[..., None, None] * A
    C_bar = orientation_average(C_ud, A, closure(A))
    M = to_mandel(C_bar)
    rhs = beta[..., _PI, _PJ] * _SQ
    e = np.linalg.solve(M, rhs[..., None])[..., 0] * _SQ                              # Mandel to engineering shears: gamma = sqrt(2) e_M
    return to_voigt(C_bar), e


def isotropic_shrinkage_coefficients(E_m, nu_m, E_f, nu_f, c, aspect, closure=None):

    """(a, b) such that the material with randomly oriented fibres (A = I/3) has the isotropic eigenstrain a eps_m + b eps_f, with eps_m and eps_f the isotropic strains of the
    matrix and of the fibre (the eigenstrain is linear in them): a is the share of the contraction of the matrix that the composite keeps (about 0.7 for glass in
    polypropylene), b that of the fibre. Used to find the strain of the matrix that reproduces a measured composite."""

    A = np.eye(3) / 3.0
    _, e1 = oriented_materials(E_m, nu_m, E_f, nu_f, c, aspect, 1.0, 0.0, A, closure)
    _, e2 = oriented_materials(E_m, nu_m, E_f, nu_f, c, aspect, 0.0, 1.0, A, closure)
    return float(e1[0]), float(e2[0])
