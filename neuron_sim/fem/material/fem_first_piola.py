"""First Piola–Kirchhoff stress for tetrahedral deformation gradients."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_first_piola",
    summary="First Piola-Kirchhoff stress P = F S for tetrahedral deformation gradients.",
    reference=("fem_first_piola",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)


def fem_first_piola(gradient: np.ndarray, second_piola: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return P = F @ S, generally nonsymmetric even for symmetric S.

    Both tensors have shape (nenv, nelem, 3, 3) and the same precision.
    Boolean reference validity broadcasts over the leading axes. Invalid
    references give zero; singular current gradients remain admissible.
    """
    if gradient.ndim != 4 or gradient.shape[-2:] != (3, 3) or second_piola.shape != gradient.shape:
        raise ValueError('expected gradient and second Piola stress (nenv, nelem, 3, 3)')
    if gradient.dtype not in (np.float32, np.float64) or second_piola.dtype != gradient.dtype:
        raise TypeError('gradient and stress must share a float32 or float64 dtype')
    valid = np.broadcast_to(valid, gradient.shape[:2])
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean reference validity')

    result = np.zeros_like(gradient)
    result[valid] = gradient[valid] @ second_piola[valid]
    return result
