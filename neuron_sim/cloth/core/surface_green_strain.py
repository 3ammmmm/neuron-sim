"""Green–Lagrange strain in the ordered triangle's reference tangent frame."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="surface_green_strain",
    summary="Green-Lagrange strain in the ordered triangle's reference tangent frame.",
    reference=("surface_green_strain",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)


def surface_green_strain(gradient: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Map tangent gradients (..., 3, 2) to material strains (..., 2, 2).

    Boolean reference validity broadcasts over the leading axes. Invalid
    faces give zero; a valid face collapsed to a point gives -I/2.
    """
    if gradient.shape[-2:] != (3, 2):
        raise ValueError('expected tangent gradients with shape (..., 3, 2)')
    if gradient.dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 gradients')
    valid = np.broadcast_to(valid, gradient.shape[:-2])
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean reference validity')

    mask = valid[..., None, None]
    tangent = np.where(mask, gradient, 0)
    metric = tangent.swapaxes(-2, -1) @ tangent
    return np.where(mask, (metric - np.eye(2, dtype=gradient.dtype)) * 0.5, 0)
