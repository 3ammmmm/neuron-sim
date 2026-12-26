# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/scan.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Reference-only body sweeps over cached static levels.

The callback fn(body_ids, carry) returns an array (len(body_ids), *value_shape).
The drivers return (nbody, *value_shape) in model order. Environment axes, if
any, are part of value_shape; only this temporary scan axis is body-first.
Callbacks may close over arbitrary per-body input arrays. Inputs are not
mutated. World has no parent; it is never accumulated into itself.
"""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.tree import body_levels

OPERATOR = Operator(
    name="scan",
    summary="Parent-to-child and child-to-parent sweeps over the body tree, one level at a time.",
    reference=("sweep_down", "sweep_up"),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _values(fn, indices, carry, result, nbody):
    values = np.asarray(fn(indices, carry))
    if values.ndim == 0 or values.shape[0] != len(indices):
        raise ValueError("Sweep callback must return one value per body.")
    if result is None:
        result = np.empty((nbody, *values.shape[1:]), dtype=values.dtype)
    if values.shape[1:] != result.shape[1:] or values.dtype != result.dtype:
        raise ValueError("Sweep callback shape and dtype must agree across levels.")
    result[indices] = values
    return result


def sweep_down(model, fn):
    """Parent-to-child sweep; world carry is None, others receive parent values."""
    result = None
    for indices in body_levels(model):
        carry = None if result is None else result[model.body_parentid[indices]]
        result = _values(fn, indices, carry, result, model.nbody)
    return result


def sweep_up(model, fn):
    """Child-to-parent sweep; carry sums immediate child outputs with add.at.

    The deepest level receives None. Other levels receive accumulated values,
    zero for bodies without children. Siblings sharing a parent all contribute.
    """
    result = accumulated = None
    for indices in reversed(body_levels(model)):
        carry = None if accumulated is None else accumulated[indices]
        result = _values(fn, indices, carry, result, model.nbody)
        if accumulated is None:
            accumulated = np.zeros_like(result)
        nonworld = indices[indices != 0]
        np.add.at(accumulated, model.body_parentid[nonworld], result[nonworld])
    return result
