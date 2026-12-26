"""Fixed-budget scalar projected Gauss-Seidel in constraint row space."""

import numpy as np


def pgs_scalar_sweep(matrix, rhs, efc_force, efc_active, unilateral, iterations):
    """Minimize 0.5 f.T A f - rhs.T f on each environment's active rows.

    A (matrix) is SPD, shaped (nenv, nrow, nrow). All vectors have shape
    (nenv, nrow); floating inputs share float32 or float64 precision.
    Boolean unilateral selects f >= 0, otherwise the row is an unbounded
    equality. Boolean efc_active excludes inactive rows and columns.

    Starting from efc_force, visit rows in ascending order exactly iterations
    times. Each row uses this sweep's lower rows and the previous sweep's
    higher rows, then projects immediately. Zero sweeps keep active seeds.
    Return (f, A f - rhs), both zero on inactive rows. The residual is raw,
    not projected, so it may be positive at a unilateral lower bound.
    """
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    force = np.where(efc_active, efc_force, 0)
    rhs = np.where(efc_active, rhs, 0)
    diagonal = np.where(efc_active, matrix.diagonal(axis1=1, axis2=2), 1)
    coupling = np.where(efc_active[:, :, None] & efc_active[:, None, :], matrix, 0)
    rows = np.arange(force.shape[1])
    coupling[:, rows, rows] = 0

    for _ in range(iterations):
        for row in range(force.shape[1]):
            other = np.einsum('er,er->e', coupling[:, row], force)
            candidate = (rhs[:, row] - other) / diagonal[:, row]
            force[:, row] = np.where(unilateral[:, row], np.maximum(candidate, 0), candidate)

    residual = diagonal * force + np.einsum('ers,es->er', coupling, force) - rhs
    return force, residual
