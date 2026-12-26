"""Fixed-budget projected Gauss-Seidel for box-constrained row blocks."""

import numpy as np

INACTIVE, ZERO_RESPONSE, FREE, LOWER, UPPER, FIXED = range(6)


def pgs_coupled_sweep(matrix, rhs, lower, upper, efc_force, efc_active, order, iterations):
    """Return accumulated force, raw exit residual A f - rhs, and row status.

    Matrix is (nenv, nrow, nrow), SPD on participating nonzero-response
    rows. Vectors are (nenv, nrow), with boolean efc_active and common
    float32 or float64 precision otherwise. Order is one permutation shared
    by all environments. Bounds may be infinite and lower <= upper.

    Inactive and zero-diagonal rows contribute nothing and return two zeros.
    Other seeds are used once, unchanged until visited (including zero sweeps).
    Each visit projects the full coordinate before the next row reads it.
    Status describes exit position: at/below lower, at/above upper, free
    between bounds, or fixed for equal bounds. It is not a KKT test.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    rows = np.arange(efc_force.shape[1])
    order = np.asarray(order)
    if order.size and not np.issubdtype(order.dtype, np.integer):
        raise ValueError('order must contain integer indices')
    if order.shape != rows.shape or not np.array_equal(np.sort(order), rows):
        raise ValueError('order must be a permutation of row indices')

    diagonal = matrix.diagonal(axis1=1, axis2=2)
    live = efc_active & (diagonal != 0)
    diagonal = np.where(live, diagonal, 1)
    force = np.where(live, efc_force, 0)
    rhs = np.where(live, rhs, 0)
    coupling = np.where(live[:, :, None] & live[:, None, :], matrix, 0)
    coupling[:, rows, rows] = 0

    for _ in range(iterations):
        for row in order:
            other = np.einsum('er,er->e', coupling[:, row], force)
            candidate = (rhs[:, row] - other) / diagonal[:, row]
            projected = np.clip(candidate, lower[:, row], upper[:, row])
            force[:, row] = np.where(live[:, row], projected, 0)

    residual = diagonal * force + np.einsum('ers,es->er', coupling, force) - rhs
    state = np.select(
        [~efc_active, ~live, lower == upper, force <= lower, force >= upper],
        [INACTIVE, ZERO_RESPONSE, FIXED, LOWER, UPPER], default=FREE,
    )
    return force, residual, state
