"""Stateless initial-state perturbations for scalar joints.

Starting at 0x9e3779b9, fold seed, stable environment ID, reset count and
2 * joint ID + (0 for qpos, 1 for qvel), in that order. Each fold XORs in
the word, then applies MurmurHash3 fmix32: xor-shift-right 16, multiply by
0x85ebca6b, xor-shift-right 13, multiply by 0xc2b2ae35, xor-shift-right 16.
All operations are unsigned modulo 2**32. Scale the upper 24 bits by 2**-24
to get u in [0, 1); evaluate base + (lo + (hi - lo) * u) in state precision.
"""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.types import JointType, Model

OPERATOR = Operator(
    name="environment_randomization",
    summary="Stateless per-environment perturbations of scalar joint positions and velocities at reset.",
    reference=("randomize_initial_state",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)


def _words(value, shape, name):
    words = np.asarray(value)
    if words.shape != shape or (words.size and words.dtype.kind not in 'iu'):
        raise ValueError(f'{name} must contain integers of shape {shape}')
    if np.any(words < 0) or np.any(words > 0xffffffff):
        raise ValueError(f'{name} outside uint32 range')
    return words.astype(np.uint32)


def _fold(state, word):
    bits = state ^ word
    bits = (bits ^ (bits >> 16)) * np.uint32(0x85ebca6b)
    bits = (bits ^ (bits >> 13)) * np.uint32(0xc2b2ae35)
    return bits ^ (bits >> 16)


def randomize_initial_state(model: Model, *, qpos, qvel, seed, env_ids, reset_counts, ranges, selected=None):
    """Return independent qpos/qvel copies suitable for Sim.write.

    Pass the same baseline (e.g. Sim.read after reset) for replay. env_ids
    and reset_counts are uint32 identities aligned with rows, not indices.
    selected is an optional boolean row mask. ranges maps (field, joint ID)
    to additive (low, high) bounds. Intersect position offsets with joint
    limits before sampling; reject empty intersections. Equal bounds are fixed.
    """
    dtype = qpos.dtype
    if dtype not in (np.float32, np.float64) or qvel.dtype != dtype:
        raise TypeError('qpos and qvel must share float32 or float64 dtype')
    if qpos.ndim != 2 or qpos.shape[1] != model.nq or qvel.shape != (len(qpos), model.nv):
        raise ValueError('expected qpos/vel shapes (nenv, nq) and (nenv, nv)')
    shape = (len(qpos),)
    ids = _words(env_ids, shape, 'env_ids')
    counts = _words(reset_counts, shape, 'reset_counts')
    mask = np.ones(shape, dtype=bool) if selected is None else np.asarray(selected)
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError('selected must be a boolean mask of shape (nenv,)')
    start = np.full(mask.sum(), 0x9e3779b9, dtype=np.uint32)
    state = _fold(_fold(_fold(start, _words(seed, (), 'seed')), ids[mask]), counts[mask])
    result = {'qpos': qpos.copy(), 'qvel': qvel.copy()}
    for (field, joint), bounds in ranges.items():
        if field not in result:
            raise ValueError('only qpos and qvel can be randomized')
        if isinstance(joint, bool) or not isinstance(joint, (int, np.integer)) or not 0 <= joint < model.njnt:
            raise ValueError('invalid joint ID')
        if model.jnt_type[joint] not in (JointType.HINGE, JointType.SLIDE):
            raise ValueError('only hinge and slide joints can be randomized')
        limits = np.asarray(bounds, dtype=dtype)
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] > limits[1]:
            raise ValueError('expected finite ordered offset bounds')
        low, high = limits
        velocity = field == 'qvel'
        column = (model.jnt_dofadr if velocity else model.jnt_qposadr)[joint]
        base = result[field][mask, column]
        if not velocity and model.jnt_limited[joint]:
            lower, upper = model.jnt_range[joint].astype(dtype)
            low = np.maximum(low, lower - base)
            high = np.minimum(high, upper - base)
            if np.any(low > high):
                raise ValueError('offset range misses joint limits')
        bits = _fold(state, np.uint32(2 * int(joint) + velocity))
        unit = (bits >> 8).astype(dtype) * dtype.type(2**-24)
        result[field][mask, column] = base + (low + (high - low) * unit)
    return result
