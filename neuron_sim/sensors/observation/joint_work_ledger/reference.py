"""Per-joint mechanical power and episode work from staged batched Data."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.support import reference as _support
from neuron_sim.types import Data, Model


class JointWork(NamedTuple):
    positive: np.ndarray
    negative: np.ndarray
    net: np.ndarray


class LedgerResult(NamedTuple):
    power: np.ndarray
    state: JointWork
    final: JointWork
    final_valid: np.ndarray


def _mask(value, size, default):
    if value is None:
        return np.full(size, default, dtype=bool)
    value = np.asarray(value)
    if value.shape != (size,) or value.dtype != np.bool_:
        raise ValueError("valid and done must be boolean vectors per environment")
    return value


def joint_work_ledger(model: Model, data: Data, dt, *, state=None, valid=None, done=None, reset_ids=()):
    """Integrate one frame, passing the returned state to the next call.

    Power and work have shape (nenv, njnt, 4): actuator, passive, applied
    (including body wrenches), total. Split each channel after the joint dot
    product; negative work is signed. Use current position-stage geometry
    for nonzero xfrc_applied. dt is scalar or per environment.

    Invalid rows have zero power and ignore done. Valid done rows snapshot
    work including this step, then clear. Other snapshots are zero. Explicit
    reset_ids clear after the step even on invalid rows, without forcing done.
    """
    size, dtype = data.qvel.shape[0], data.qvel.dtype
    valid = _mask(valid, size, True)
    finished = valid & _mask(done, size, False)
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("reset_ids must be an integer sequence")
    if np.any(ids < 0) or np.any(ids >= size):
        raise IndexError("reset_ids outside batch")
    clear = finished.copy()
    clear[ids.astype(np.intp)] = True
    step = np.asarray(dt, dtype=dtype)
    if step.shape not in ((), (size,)):
        raise ValueError("dt must be scalar or per environment")
    step = np.broadcast_to(step, (size,))[valid]
    if not np.isfinite(step).all() or np.any(step < 0):
        raise ValueError("valid dt must be finite and nonnegative")

    power = np.zeros((size, model.njnt, 4), dtype=dtype)
    applied = data.qfrc_applied[valid]
    if np.any(data.xfrc_applied[valid, 1:]):
        applied += _support.xfrc_accumulate(model, data)[valid]
    velocity = data.qvel[valid]
    for channel, force in enumerate((data.qfrc_actuator[valid], data.qfrc_passive[valid], applied)):
        power[valid, :, channel] = np.add.reduceat(force * velocity, model.jnt_dofadr, axis=1)
    power[..., 3] = power[..., :3].sum(axis=-1)

    if state is None:
        work = JointWork(*(np.zeros_like(power) for _ in range(3)))
    else:
        if any(field.shape != power.shape or field.dtype != dtype for field in state):
            raise ValueError("state must match batch, joint count and precision")
        work = JointWork(*(field.copy() for field in state))
    delta = power[valid] * step[:, None, None]
    work.positive[valid] += np.maximum(delta, 0)
    work.negative[valid] += np.minimum(delta, 0)
    work.net[valid] += delta
    final = JointWork(*(np.where(finished[:, None, None], field, 0) for field in work))
    for field in work:
        field[clear] = 0
    return LedgerResult(power, work, final, finished)
