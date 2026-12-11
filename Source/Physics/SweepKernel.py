"""Gauss-Seidel sweeps on a CSR matrix, compiled with numba (optional: without it `available` is False and the caller keeps its own
solver).

The sweep visits the unknowns in a given order. In upwind convection each cell depends on those upstream, so with the unknowns ordered
along the flow (decreasing pressure) the matrix is almost lower triangular and a few sweeps solve it.
"""

import numpy as np

try:
    import numba
except ImportError:                                                          # pragma: no cover
    numba = None

available = numba is not None


def _sweeps(indptr, indices, data, diagonal, b, x, order, rtol, max_sweeps):

    """Sweeps x in place until the residual of the rows scaled by the diagonal is below rtol of the scaled b; returns the number of
    sweeps, or -1 if it did not converge."""

    n = x.shape[0]
    reference = 0.0
    for i in range(n):
        reference += (b[i] / diagonal[i]) ** 2
    target = rtol * rtol * reference
    for sweep in range(1, max_sweeps + 1):
        change = 0.0
        for m in range(n):
            i = order[m]
            r = b[i]
            for p in range(indptr[i], indptr[i + 1]):
                r -= data[p] * x[indices[p]]
            step = r / diagonal[i]
            x[i] += step
            change += step * step
        # the changes of a sweep are the residuals met on the way: only then is the whole residual worth computing
        if change <= 100.0 * target:
            norm = 0.0
            for i in range(n):
                r = b[i]
                for p in range(indptr[i], indptr[i + 1]):
                    r -= data[p] * x[indices[p]]
                norm += (r / diagonal[i]) ** 2
            if norm <= target:
                return sweep
    return -1


if available:
    try:
        _sweeps = numba.njit(cache=True, nogil=True)(_sweeps)
    except (RuntimeError, OSError):                                          # no place for the cache (a packaged application)
        _sweeps = numba.njit(nogil=True)(_sweeps)


def gauss_seidel(A, diagonal, b, order, rtol, max_sweeps=50):

    """x with A x = b (A in CSR, its diagonal given, b one column), starting from b / diagonal; None if the sweeps do not converge."""

    x = np.ascontiguousarray(b / diagonal, dtype=float)
    done = _sweeps(A.indptr, A.indices, A.data, diagonal, np.ascontiguousarray(b, dtype=float), x, order, rtol, max_sweeps)
    return x if done > 0 else None
