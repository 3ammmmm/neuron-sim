"""Batched right-looking Cholesky and triangular substitution, written from scratch.

References: MuJoCo 4.1.0 mjx/_src/solver.py (_update_gradient),
src/engine/engine_solver.c (FactorizeHessian), and MuJoCo Warp 4.1.0
_src/block_cholesky.py (fixed-size factorization and substitution).
No sparse factorization or rank-one factor updates are implemented here.
"""

import numpy as np

from neuron_sim.primitives.chol.static import MIN_DIAGONAL


def _check_matrix(matrix):
    if matrix.ndim != 3 or matrix.shape[1] != matrix.shape[2]:
        raise ValueError("Expected a matrix batch of shape (nenv, n, n).")
    if matrix.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("Expected float32 or float64 matrices.")


def factor(matrix):
    """Return (lower, failed) for symmetric matrix batch (nenv, n, n).

    Only the lower triangle is read. Each nonpositive Schur pivot is replaced
    by MIN_DIAGONAL before taking its square root; positive pivots are unchanged.
    failed is a boolean (nenv,) array, true if any pivot needed replacement.
    The result for a flagged environment is regularized, not a factor of its
    original matrix. The input is never modified and its dtype is preserved.
    """
    _check_matrix(matrix)
    work = matrix.copy()
    lower = np.zeros_like(matrix)
    failed = np.zeros(matrix.shape[0], dtype=bool)
    for column in range(matrix.shape[1]):
        pivot = work[:, column, column]
        nonpositive = pivot <= 0
        failed |= nonpositive
        lower[:, column, column] = np.sqrt(np.where(nonpositive, matrix.dtype.type(MIN_DIAGONAL), pivot))
        lower[:, column + 1:, column] = work[:, column + 1:, column] / lower[:, column, column, None]
        tail = lower[:, column + 1:, column]
        work[:, column + 1:, column + 1:] -= tail[:, :, None] * tail[:, None, :]
    return lower, failed


def solve(lower, rhs):
    """Solve lower @ lower.T @ x = rhs without modifying either input.

    lower has shape (nenv, n, n); rhs has shape (nenv, n) or (nenv, n, k).
    Both inputs must have the same float32/float64 dtype. Only the lower
    triangle is read. rhs's shape and dtype are preserved in the result.
    """
    _check_matrix(lower)
    if rhs.ndim not in (2, 3) or rhs.shape[:2] != lower.shape[:2]:
        raise ValueError("Expected rhs of shape (nenv, n) or (nenv, n, k).")
    if rhs.dtype != lower.dtype:
        raise ValueError("The factor and rhs must have the same dtype.")
    result = rhs.copy() if rhs.ndim == 3 else rhs[:, :, None].copy()
    for column in range(lower.shape[1]):
        result[:, column] /= lower[:, column, column, None]
        result[:, column + 1:] -= lower[:, column + 1:, column, None] * result[:, column, None, :]
    for column in range(lower.shape[1] - 1, -1, -1):
        result[:, column] -= np.sum(lower[:, column + 1:, column, None] * result[:, column + 1:], axis=1)
        result[:, column] /= lower[:, column, column, None]
    return result if rhs.ndim == 3 else result[:, :, 0]
