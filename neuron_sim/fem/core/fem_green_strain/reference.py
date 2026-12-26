"""Green–Lagrange strain for tetrahedral deformation gradients."""

import numpy as np


def fem_green_strain(gradient: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return material strain with the shape and precision of gradient.

    Gradient maps reference vectors to current vectors, with shape
    (nenv, nelem, 3, 3). Boolean reference validity broadcasts over the
    leading axes. Invalid references give zero; current collapse is valid.
    """
    if gradient.shape[-2:] != (3, 3):
        raise ValueError('expected deformation gradients with shape (..., 3, 3)')
    if gradient.dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 gradients')
    valid = np.broadcast_to(valid, gradient.shape[:-2])
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean reference validity')

    mask = valid[..., None, None]
    mapped = np.where(mask, gradient, 0)
    metric = mapped.swapaxes(-2, -1) @ mapped
    return np.where(mask, (metric - np.eye(3, dtype=gradient.dtype)) * 0.5, 0)
