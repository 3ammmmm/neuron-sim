"""Switchable fixed-frame projection, without pose integration or warm starting."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal.maxcoord_latch.static import BINDING as BINDING
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.constraint.maximal.maximal_fixed import reference as maximal_fixed


class LatchResult(NamedTuple):
    locked: np.ndarray
    ref_pos: np.ndarray
    ref_quat: np.ndarray
    captured: np.ndarray
    released: np.ndarray
    error: np.ndarray
    relative_velocity: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    no_response: np.ndarray


def run(xpos, xquat, local_pos, local_quat, velocity, omega, inv_inertia, inv_mass,
        lock, beta, dt, valid=True, reset=False, locked=False, ref_pos=None, ref_quat=None) -> LatchResult:
    """Feed back locked, ref_pos and ref_quat only. Inputs follow maximal_fixed.run.

    Capture frame 1 in frame 0 on entry or reset; bias only held pairs.
    Release or invalidation returns the identity reference. Reset discards
    history before edge detection. Only held pairs require previous poses.
    Rank loss keeps the lock but skips the entire six-row solve, using the
    maximal_fixed pivot cutoff (6 eps times the largest absolute entry).
    Open pairs have zero diagnostics and no_response set.
    """
    batch = (len(xpos),)
    flags = [np.broadcast_to(flag, batch) for flag in (lock, valid, reset, locked)]
    if any(flag.dtype != np.bool_ for flag in flags):
        raise ValueError('expected boolean latch flags')
    lock, valid, reset, previous = flags
    previous = previous & ~reset
    locked = valid & lock
    held = previous & locked
    captured = locked & ~previous
    released = previous & ~locked

    dtype = xpos.dtype
    identity = np.array([1, 0, 0, 0], dtype=dtype)
    if ref_pos is None or ref_quat is None:
        if held.any():
            raise ValueError('held pairs require reference poses')
        ref_pos, ref_quat = np.zeros(3, dtype=dtype), identity
    if ref_pos.dtype != dtype or ref_quat.dtype != dtype:
        raise ValueError('expected matching reference dtype')
    frame = _math.quat_mul(xquat, local_quat)
    inverse = _math.quat_inv(frame[:, 0])
    arm = _math.rotate(local_pos, xquat)
    offset = xpos[:, 1] - xpos[:, 0] + arm[:, 1] - arm[:, 0]
    position = _math.rotate(offset, inverse)
    rotation = _math.normalize(_math.quat_mul(inverse, frame[:, 1]))
    ref_pos = np.where(held[:, None], ref_pos, np.where(captured[:, None], position, 0))
    ref_quat = np.where(held[:, None], ref_quat, np.where(captured[:, None], rotation, identity))

    result = maximal_fixed.run(xpos, xquat, local_pos, local_quat, ref_pos, ref_quat, velocity, omega,
                               inv_inertia, inv_mass, np.where(held, beta, 0), dt, locked)
    prescribed = (inv_mass == 0) & np.all(inv_inertia == 0, axis=(-2, -1))
    keep = (result.no_response[:, None] | prescribed)[..., None]
    return LatchResult(locked, ref_pos, ref_quat, captured, released,
                       np.where(held[:, None], result.error, 0),
                       np.where(locked[:, None], result.relative_velocity, 0),
                       np.where(locked[:, None, None], result.response, 0), result.impulse,
                       np.where(keep, velocity, result.velocity), np.where(keep, omega, result.omega),
                       result.no_response)
