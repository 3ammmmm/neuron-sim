"""Independent PBD distance projections; no accumulation or position update."""

import numpy as np


def pbd_distance(endpoints, xpos, invmass, rest_length, valid):
    """Return first and second corrections (E, C, 3) and solvability (E, C).

    Integer endpoints (C, 2) index particles in xpos (E, P, 3), even for
    disabled slots. Nonnegative invmass (E, P) and rest_length (E, C) use
    the position dtype. valid (E, C) is boolean. A satisfied constraint is
    solvable; disabled, coincident or doubly fixed pairs return False and
    two zero vectors. No distance cutoff or fallback direction is used.
    """
    first, second = endpoints.T
    delta = xpos[:, second] - xpos[:, first]
    length = np.hypot.reduce(delta, axis=-1)
    weight_first = invmass[:, first]
    weight_second = invmass[:, second]
    total = weight_first + weight_second
    solvable = valid & (length > 0) & (total > 0)

    direction = delta / np.where(solvable, length, 1)[..., None]
    error = np.where(solvable, length - rest_length, 0)
    correction = direction * error[..., None]
    divisor = np.where(solvable, total, 1)
    return (
        correction * (weight_first / divisor)[..., None],
        -correction * (weight_second / divisor)[..., None],
        solvable,
    )
