"""Frame-local sleep state for batched maximal-coordinate rigid bodies."""

from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.flags import bit


class SleepResult(NamedTuple):
    quiet_time: np.ndarray
    asleep: np.ndarray
    flags: np.ndarray


def _components(body_island, dynamic, edges, valid):
    nbody = body_island.shape[1]
    connected = (body_island[:, :, None] == body_island[:, None, :]) & (body_island[:, :, None] >= 0)
    connected |= np.eye(nbody, dtype=bool)
    in_range = ((edges >= 0) & (edges < nbody)).all(axis=-1)
    env, slot = np.nonzero(valid & in_range)
    left, right = edges[env, slot].T
    connected[env, left, right] = True
    connected[env, right, left] = True
    connected &= dynamic[:, :, None] & dynamic[:, None, :]
    for pivot in range(nbody):
        connected |= connected[:, :, pivot, None] & connected[:, None, pivot, :]
    return connected, (valid & ~in_range).any(axis=1)


def run(body_island, dynamic, velocity, omega, linear_threshold, angular_threshold, sleep_duration,
        dt, quiet_time, asleep, wake, edges, valid, flags=None) -> SleepResult:
    """Advance one frame without modifying inputs.

    Body fields have shape (nenv, nbody), velocities append a world xyz axis.
    Nonnegative labels group bodies; -1 is unassigned, not a shared island.
    Valid undirected edges (nenv, nedge, 2) join groups for this frame only.
    Fixed bodies neither participate nor relay wake and return zero/False.
    Thresholds, duration and positive dt are scalars or per-environment.

    A speed norm strictly above its limit, explicit wake, or a mix of sleeping
    and awake members resets the entire component, even for duration zero.
    Otherwise take the minimum inherited body timer plus dt, capped at the
    duration. Fully sleeping groups stay asleep. Splits inherit body state.
    Bad dynamic state resets its component; bad parameters or an invalid live
    endpoint reset the environment. Both OR BAD_STATE into per-env flags.
    """
    nenv, nbody = body_island.shape
    dtype = velocity.dtype
    if dtype not in (np.float32, np.float64) or omega.dtype != dtype or quiet_time.dtype != dtype:
        raise ValueError('expected matching float32 or float64 velocities and timers')
    if velocity.shape != (nenv, nbody, 3) or omega.shape != velocity.shape or any(
        field.shape != body_island.shape for field in (dynamic, quiet_time, asleep, wake)
    ):
        raise ValueError('inconsistent body shapes')
    if valid.ndim != 2 or valid.shape[0] != nenv or edges.shape != (*valid.shape, 2):
        raise ValueError('expected edge pairs and matching validity mask')
    if any(field.dtype != np.bool_ for field in (dynamic, asleep, wake, valid)):
        raise ValueError('expected boolean masks')
    if body_island.dtype.kind != 'i' or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer island labels and endpoints')

    connected, bad_env = _components(body_island, dynamic, edges, valid)
    linear, angular, duration, step = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (nenv,))[:, None]
        for value in (linear_threshold, angular_threshold, sleep_duration, dt)
    )
    for value in (linear, angular, duration, step):
        bad_env |= ~np.isfinite(value[:, 0]) | (value[:, 0] < 0)
    bad_env |= step[:, 0] == 0
    bad = (body_island < -1) | ~np.isfinite(quiet_time) | (quiet_time < 0)
    moving = wake.copy()
    for speed, limit in ((velocity, linear), (omega, angular)):
        bad |= (~np.isfinite(speed) | (np.abs(speed) > 1e10)).any(axis=-1)
        moving |= np.hypot.reduce(np.where((dynamic & ~bad)[..., None], speed, 0), axis=-1) > limit

    def any_member(mask):
        return (connected & mask[:, None, :]).any(axis=2)

    sleeping = any_member(asleep)
    mixed = sleeping & any_member(~asleep)
    reset = ~dynamic | bad_env[:, None] | any_member(moving | bad) | mixed
    timers = np.broadcast_to(quiet_time[:, None, :], connected.shape)
    inherited = np.min(timers, axis=2, where=connected, initial=np.inf)
    with np.errstate(over='ignore', invalid='ignore'):
        elapsed = np.minimum(inherited + step, duration)
    elapsed = np.where(reset, 0, np.where(sleeping, duration, elapsed))
    next_asleep = ~reset & (elapsed >= duration)
    if flags is None:
        flags = np.zeros(nenv, np.int32)
    if flags.shape != (nenv,) or flags.dtype.kind not in 'iu':
        raise ValueError('expected integer flags per environment')
    fault = bad_env | (bad & dynamic).any(axis=1)
    return SleepResult(elapsed, next_asleep, flags | (fault.astype(flags.dtype) << bit('BAD_STATE')))
