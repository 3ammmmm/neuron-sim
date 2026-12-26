"""Mechanical power and work from one pre-integration actuator frame."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class Ledger(NamedTuple):
    net: np.ndarray
    positive: np.ndarray
    negative: np.ndarray


class ActuatorWorkView(NamedTuple):
    actuator_velocity: np.ndarray
    actuator_power: Ledger
    group_power: Ledger
    episode_work: Ledger
    final_valid: np.ndarray
    final_work: Ledger
    next_work: Ledger


def actuator_work_view(actuator_moment, qvel, actuator_force, group_ids, ngroup, dt, old_work=None, *, reset=None):
    """Read (E,A,V), (E,V), (E,A) arrays and one group index per output.

    Use actual force, not control or motor-side torque. Negative entries stay
    signed. dt is elapsed time, scalar or (E,). Work ledgers are (E,ngroup);
    pass next_work back as old_work with the same group mapping. episode_work
    includes this frame. Boolean reset rows snapshot it into final_work, then
    clear next_work. Other final_work rows are zero.
    """
    moment, velocity, force = map(np.asarray, (actuator_moment, qvel, actuator_force))
    dtype = velocity.dtype
    if dtype not in (np.float32, np.float64) or moment.dtype != dtype or force.dtype != dtype:
        raise ValueError("expected matching float32 or float64 inputs")
    nenv, nout, nv = moment.shape
    if velocity.shape != (nenv, nv) or force.shape != (nenv, nout):
        raise ValueError("inconsistent qvel or actuator_force shape")
    if isinstance(ngroup, bool) or not isinstance(ngroup, (int, np.integer)) or ngroup < 0:
        raise ValueError("ngroup must be a nonnegative integer")
    ids = np.asarray(group_ids)
    if ids.shape != (nout,) or (nout and ids.dtype.kind not in 'iu') or np.any(ids < 0) or np.any(ids >= ngroup):
        raise ValueError("expected one integer group index in [0, ngroup) per output")
    ids = ids.astype(np.intp, copy=False)
    elapsed = np.asarray(dt)
    if elapsed.shape not in ((), (nenv,)) or elapsed.dtype.kind not in 'fiu' or np.any(elapsed < 0):
        raise ValueError("dt must be nonnegative, scalar or per environment")
    elapsed = elapsed.astype(dtype, copy=False)[..., None]
    if not np.isfinite(elapsed).all():
        raise ValueError("dt must be finite")
    ended = np.zeros(nenv, bool) if reset is None else np.asarray(reset).copy()
    if ended.shape != (nenv,) or ended.dtype != np.bool_:
        raise ValueError("reset must be a boolean vector per batch")
    shape = (nenv, ngroup)
    if old_work is not None and (not isinstance(old_work, Ledger) or any(
        value.shape != shape or value.dtype != dtype for value in old_work
    )):
        raise ValueError("old_work must be a matching group ledger")

    actuator_velocity = _math._dot(moment, velocity[:, None, :])
    power = actuator_velocity * force
    channels = Ledger(power, np.maximum(power, 0), np.minimum(power, 0))

    def group(values):
        total = np.zeros(shape, dtype)
        np.add.at(total, (slice(None), ids), values)
        return total

    grouped = Ledger(*map(group, channels))
    work = Ledger(*(values * elapsed for values in grouped))
    if old_work is not None:
        work = Ledger(*map(np.add, old_work, work))
    final = Ledger(*(np.where(ended[:, None], values, 0) for values in work))
    following = Ledger(*(np.where(ended[:, None], 0, values) for values in work))
    return ActuatorWorkView(actuator_velocity, channels, grouped, work, ended, final, following)
