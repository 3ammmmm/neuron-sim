"""Independent signed tetrahedral volume projections without accumulation."""

import numpy as np


def pbd_volume(endpoints, xpos, invmass, rest_volume, strength, valid):
    """Return four (E, C, 3) corrections, signed volume and solvability (E, C).

    Shared integer endpoints (C, 4) index xpos (E, P, 3) and nonnegative
    invmass (E, P), including disabled slots. Signed rest_volume and strength
    (E, C) share the position dtype. Boolean valid gates the response, not
    the volume. Zero strength or residual does not change solvability.
    """
    first, second, third, fourth = endpoints.T
    origin = xpos[:, first]
    edge2 = xpos[:, second] - origin
    edge3 = xpos[:, third] - origin
    edge4 = xpos[:, fourth] - origin
    normal = np.cross(edge3, edge4)
    volume = np.sum(edge2 * normal, axis=-1) / 6
    grad2 = normal / 6
    grad3 = np.cross(edge4, edge2) / 6
    grad4 = np.cross(edge2, edge3) / 6
    grad1 = -(grad2 + grad3 + grad4)
    gradients = np.stack((grad1, grad2, grad3, grad4), axis=2)
    weights = invmass[:, endpoints]
    denominator = np.sum(weights * np.sum(gradients * gradients, axis=-1), axis=-1)
    solvable = valid & (denominator > 0)
    scale = np.zeros_like(volume)
    np.divide(strength * (rest_volume - volume), denominator, out=scale, where=solvable)
    corrections = (scale[..., None] * weights)[..., None] * gradients
    return (*np.moveaxis(corrections, 2, 0), volume, solvable)
