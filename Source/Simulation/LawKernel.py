"""Compiled contractions of GradientLawTerm (docs/PLAN_RENDIMIENTO_GPU_ML.md, phase B.4).

GradientLawTerm packs the values and gradients of a field with nc components in a basis W (nel, ngp, nne, nc, nc (1 + dim)) whose
entries are N_j and dN_j/dx_b on the diagonal of the components and zero elsewhere, and contracts the law's derivatives with W on
both sides. With nc components that dense W carries nc times more terms than there are: the tangent of the viscoelastic
conformation (nc = 3 or 6) spent a third of a solve there.

Here the same contraction uses the structure. Per node and Gauss point, phi_jp = (N_j, dN_j/dx_0, ..., dN_j/dx_{dim-1}), p = 0..dim,
and the law's input and output for a field are (values, gradient row by row), that is index (c, p) with p = 0 for the value and
p = 1 + b for d/dx_b. Then, for an output field o and an input field i:

    R_{j a}   = sign * sum_g w_g sum_p phi_jp r_{a p}
    K_{j a k c} = sign * sum_g w_g sum_{p q} phi_jp D_{a p, c q} phi_kq

compiled with jax (one function per pair of component counts). GradientLawTerm.compiled = False keeps the dense numpy path, the
reference that Test/test_law_kernel.py compares against.
"""

import numpy as np

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


def node_basis(disc):

    """phi (nel, ngp, nne, 1 + dim): N_j and its gradient at every Gauss point."""

    nel, ngp, nne, dim = disc.B.shape
    return np.concatenate([np.broadcast_to(disc.N[None, :, :, None], (nel, ngp, nne, 1)), disc.B], axis=-1)


def gather(phi, X):

    """Values and gradients of a field with element values X (nel, nne, nc) in the order of the law: (nel, ngp, nc (1 + dim)),
    the nc values first, then the gradient of each component row by row."""

    V = np.einsum('egjp,ejc->egcp', phi, X)                       # (nel, ngp, nc, 1 + dim)
    nel, ngp, nc, _ = V.shape
    return np.concatenate([V[..., 0], V[..., 1:].reshape(nel, ngp, -1)], axis=-1)


def _as_blocks(r, nc):

    """(..., nc (1 + dim)) in the law's order -> (..., nc, 1 + dim)."""

    values, gradients = r[..., :nc], r[..., nc:]
    return jnp.concatenate([values[..., None], gradients.reshape(gradients.shape[:-1] + (nc, -1))], axis=-1)


@jax.jit
def _residual(w, phi, r):
    nc = r.shape[-1] // phi.shape[-1]
    return jnp.einsum('eg,egjp,egap->eja', w, phi, _as_blocks(r, nc))


def residual(w, phi, r, sign):

    """Element residual (nel, nne * nc) of an output field from its part r (nel, ngp, nc (1 + dim)) of the law's values."""

    Re = np.asarray(_residual(w, phi, r))
    return sign * Re.reshape(Re.shape[0], -1)


def _tangent(w, phi, D, nc_o, nc_i):
    nel, ngp, _, n_in = D.shape
    dim = phi.shape[-1] - 1
    # rows (a, p) of the output field, then columns (c, q) of the input field
    Dr = jnp.concatenate([D[:, :, :nc_o, None, :], D[:, :, nc_o:, :].reshape(nel, ngp, nc_o, dim, n_in)], axis=3)
    D4 = jnp.concatenate([Dr[..., :nc_i, None], Dr[..., nc_i:].reshape(nel, ngp, nc_o, dim + 1, nc_i, dim)], axis=-1)
    T = jnp.einsum('egjp,egapcq->egjacq', phi, D4)
    return jnp.einsum('eg,egjacq,egkq->ejakc', w, T, phi)


_tangent_compiled = jax.jit(_tangent, static_argnums=(3, 4))


def tangent(w, phi, D, nc_o, nc_i, sign):

    """Element block (nel, nne * nc_o, nne * nc_i) from D (nel, ngp, nc_o (1 + dim), nc_i (1 + dim)): the derivative of the output
    field's part of the law with respect to the input field's part."""

    Ke = np.asarray(_tangent_compiled(w, phi, D, nc_o, nc_i))
    nel, nne = Ke.shape[0], Ke.shape[1]
    return sign * Ke.reshape(nel, nne * nc_o, nne * nc_i)
