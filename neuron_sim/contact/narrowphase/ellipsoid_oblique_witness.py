"""Ellipsoid-side witness for the external shallow sphere contact."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ellipsoid_oblique_witness",
    summary="Project exterior sphere centers onto an ellipsoid surface in world coordinates.",
    reference=("ellipsoid_oblique_witness",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def ellipsoid_oblique_witness(size, sphere_pos, ellipsoid_pos, ellipsoid_mat):
    """Project exterior sphere centers onto the ellipsoid, in world coordinates.

    size holds the shared semiaxes; columns of ellipsoid_mat are world axes.
    For local center p the closest point has coordinates a² p / (a² + t).
    Its ellipsoid level decreases to one at the unique positive multiplier t.
    """
    local = np.vecmat(sphere_pos - ellipsoid_pos, ellipsoid_mat)
    size = np.asarray(size, dtype=local.dtype)
    squared = size * size
    numerator = size * local
    upper = np.linalg.norm(numerator, axis=-1, keepdims=True)
    lower = np.zeros_like(upper)
    middle = upper * .5
    while np.any((lower < middle) & (middle < upper)):
        scaled = numerator / (squared + middle)
        outside = np.sum(scaled * scaled, axis=-1, keepdims=True) > 1
        lower = np.where(outside, middle, lower)
        upper = np.where(outside, upper, middle)
        middle = lower + (upper - lower) * .5
    witness = local * (squared / (squared + middle))
    return ellipsoid_pos + np.matvec(ellipsoid_mat, witness)
