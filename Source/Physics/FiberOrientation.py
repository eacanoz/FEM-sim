# Orientation of short fibres in a flowing melt: the second-order orientation tensor A = <p p> (symmetric, trace 1) with the Folgar-Tucker
# equation of Advani and Tucker,
#
#     dA/dt = W A - A W + xi (D A + A D - 2 A4 : D) + 2 C_I gamma_dot (I - 3 A),     xi = (r^2 - 1) / (r^2 + 1),
#
# L_ij = d u_i / d x_j, D = (L + L^T) / 2, W = (L - L^T) / 2, gamma_dot = sqrt(2 D : D), r the aspect ratio of the fibre, C_I the
# interaction coefficient (0: dilute, Jeffery orbits). A4 = <p p p p> is closed from A:
#
#   linear     A4_ijkl = -1/35 (d_ij d_kl + d_ik d_jl + d_il d_jk) + 1/7 (A_ij d_kl + A_ik d_jl + A_il d_jk + A_kl d_ij + A_jl d_ik + A_jk d_il)
#              (exact for the isotropic state)
#   quadratic  A4_ijkl = A_ij A_kl                                                       (exact for the aligned state A = p p)
#   hybrid     (1 - f) linear + f quadratic, f = 1 - 27 det A                              (Advani and Tucker 1990)
#
# `FolgarTucker.advance` integrates the equation over dt for any number of states at once (arrays (..., 3, 3)) with Runge-Kutta 4 in
# substeps of at most `max_strain` of strain gamma_dot dt (a power of two of them for each state, from its own strain), keeping the trace
# at 1. A4 : D is evaluated in closed form (no 3x3x3x3 array). SI units.

import numpy as np

_I = np.eye(3)


def closure_linear(A):
    d = _I
    return (-(1.0 / 35.0) * (np.einsum('ij,kl->ijkl', d, d) + np.einsum('ik,jl->ijkl', d, d) + np.einsum('il,jk->ijkl', d, d))
            + (1.0 / 7.0) * (np.einsum('...ij,kl->...ijkl', A, d) + np.einsum('...ik,jl->...ijkl', A, d) + np.einsum('...il,jk->...ijkl', A, d)
                             + np.einsum('...kl,ij->...ijkl', A, d) + np.einsum('...jl,ik->...ijkl', A, d) + np.einsum('...jk,il->...ijkl', A, d)))


def closure_quadratic(A):
    return np.einsum('...ij,...kl->...ijkl', A, A)


def closure_hybrid(A):
    f = (1.0 - 27.0 * np.linalg.det(A))[..., None, None, None, None]
    f = np.clip(f, 0.0, 1.0)
    return (1.0 - f) * closure_linear(A) + f * closure_quadratic(A)


CLOSURES = {'linear': closure_linear, 'quadratic': closure_quadratic, 'hybrid': closure_hybrid}


def _sym_pair(A, D):
    AD = A @ D
    return AD + np.swapaxes(AD, -1, -2)


def contract_linear(A, D):

    """A4 : D of the linear closure without building A4: -1/35 (I tr D + 2 D) + 1/7 (A tr D + I (A : D) + 2 (A D + D A))."""

    trD = np.trace(D, axis1=-2, axis2=-1)[..., None, None]
    AD = np.einsum('...ij,...ij->...', A, D)[..., None, None]
    return (-(1.0 / 35.0) * (_I * trD + 2.0 * D) + (1.0 / 7.0) * (A * trD + _I * AD + 2.0 * (_sym_pair(A, D) )))


def contract_quadratic(A, D):
    return A * np.einsum('...ij,...ij->...', A, D)[..., None, None]


def contract_hybrid(A, D):
    f = np.clip(1.0 - 27.0 * np.linalg.det(A), 0.0, 1.0)[..., None, None]
    return (1.0 - f) * contract_linear(A, D) + f * contract_quadratic(A, D)


CONTRACTIONS = {'linear': contract_linear, 'quadratic': contract_quadratic, 'hybrid': contract_hybrid}


def to_voigt(A):

    """The six independent components (xx, yy, zz, xy, xz, yz) of tensors (..., 3, 3), as (..., 6)."""

    return np.stack([A[..., 0, 0], A[..., 1, 1], A[..., 2, 2], A[..., 0, 1], A[..., 0, 2], A[..., 1, 2]], axis=-1)


def from_voigt(a):
    A = np.empty(a.shape[:-1] + (3, 3))
    A[..., 0, 0], A[..., 1, 1], A[..., 2, 2] = a[..., 0], a[..., 1], a[..., 2]
    A[..., 0, 1] = A[..., 1, 0] = a[..., 3]
    A[..., 0, 2] = A[..., 2, 0] = a[..., 4]
    A[..., 1, 2] = A[..., 2, 1] = a[..., 5]
    return A


def velocity_gradient_shear(direction, normal, gamma_dot):

    """L = gamma_dot e n^T for a simple shear u = gamma_dot (n . x) e: the flow along the unit `direction`, its velocity changing along the
    unit `normal` (the thickness of a gap). Arrays of vectors (..., 3) and rates (...,) give L (..., 3, 3)."""

    e, n = np.asarray(direction, dtype=float), np.asarray(normal, dtype=float)
    return np.asarray(gamma_dot, dtype=float)[..., None, None] * e[..., :, None] * n[..., None, :]


class FolgarTucker:

    """dA/dt of the Folgar-Tucker equation for fibres of aspect ratio r (xi = (r^2 - 1)/(r^2 + 1)) and interaction coefficient C_I."""

    def __init__(self, aspect_ratio, C_I=0.0, closure='hybrid', max_strain=0.02):
        self.r = float(aspect_ratio)
        self.xi = (self.r ** 2 - 1.0) / (self.r ** 2 + 1.0)
        self.C_I = float(C_I)
        self.closure = CLOSURES[closure] if isinstance(closure, str) else closure
        self._contract = CONTRACTIONS.get(closure) if isinstance(closure, str) else None
        self.max_strain = float(max_strain)

    def rate(self, A, L):

        """dA/dt for the tensors A (..., 3, 3) in the velocity gradients L (..., 3, 3)."""

        LT = np.swapaxes(L, -1, -2)
        D, W = 0.5 * (L + LT), 0.5 * (L - LT)
        gamma = np.sqrt(2.0 * np.einsum('...ij,...ij->...', D, D))
        A4D = self._contract(A, D) if self._contract is not None else np.einsum('...ijkl,...kl->...ij', self.closure(A), D)
        DA = D @ A
        return (W @ A - A @ W + self.xi * (DA + np.swapaxes(DA, -1, -2) - 2.0 * A4D)
                + 2.0 * self.C_I * gamma[..., None, None] * (_I - 3.0 * A))

    def advance(self, A, L, dt):

        """A after dt in the (constant) velocity gradients L: RK4 in substeps of at most max_strain of strain, a number of them for each
        state (a power of two from its own strain, so that a state does not depend on the others); the result is symmetrized and its trace
        set to 1."""

        A = np.array(A, dtype=float)
        L = np.broadcast_to(np.asarray(L, dtype=float), A.shape)
        LT = np.swapaxes(L, -1, -2)
        D = 0.5 * (L + LT)
        gamma = np.sqrt(2.0 * np.einsum('...ij,...ij->...', D, D))
        need = gamma * dt / self.max_strain * (1.0 + 6.0 * self.C_I)
        level = np.ceil(np.log2(np.maximum(need, 1.0))).astype(int)                # 2^level substeps
        shape = A.shape
        Af, Lf, lf = A.reshape(-1, 3, 3), L.reshape(-1, 3, 3), level.reshape(-1)
        for k in np.unique(lf):
            m = lf == k
            steps = 2 ** int(k)
            h = dt / steps
            B, M = Af[m], Lf[m]
            for _ in range(steps):
                k1 = self.rate(B, M)
                k2 = self.rate(B + 0.5 * h * k1, M)
                k3 = self.rate(B + 0.5 * h * k2, M)
                k4 = self.rate(B + h * k3, M)
                B = B + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            Af[m] = B
        A = Af.reshape(shape)
        A = 0.5 * (A + np.swapaxes(A, -1, -2))
        return A / np.trace(A, axis1=-2, axis2=-1)[..., None, None]


def eigen_orientation(A):

    """The principal value and direction of A: the largest eigenvalue (1 = all aligned) and its unit vector."""

    w, v = np.linalg.eigh(A)
    return w[..., -1], v[..., :, -1]
