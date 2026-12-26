"""Batched modulo encoders feeding coupled implicit PD."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled import reference as implicit_pd_coupled


class EncoderState(NamedTuple):
    count: np.ndarray
    turns: np.ndarray
    zero: np.ndarray
    time: np.ndarray
    valid: np.ndarray
    lost: np.ndarray


class EncoderResult(NamedTuple):
    qpos: np.ndarray
    qvel: np.ndarray
    position_valid: np.ndarray
    velocity_valid: np.ndarray
    ambiguous: np.ndarray
    infeasible: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    state: EncoderState


def step(count, time, modulus, direction, zero, speed_min, speed_max, *, inertia, target_qpos, target_qvel,
         kp, kd, qfrc_applied, timestep, force_min, force_max, state=None, missing=False, rezero=False, enabled=True):
    """Process (environment, axis) counts and per-environment times in seconds.

    Encoder parameters and masks broadcast to count.shape. Keep modulus and
    direction fixed. Raw turns start at zero; position in radians is direction
    times (turns + (count - zero)/modulus) times 2*pi. Initial zero is a raw
    code. Rezero clears even lost history and uses the next usable code as zero.

    Missing, out-of-range, nonfinite or stale samples leave history untouched.
    Across the entire elapsed interval, exactly one displacement must satisfy
    the inclusive signed speed bounds (joint turns/s). Otherwise history is
    lost until rezero. State.valid denotes an anchor, not a fresh velocity.
    Invalid readings return zero; first samples give position only. Only fresh
    velocities (rad/s) permit feedback. PD timestep is independent of sampling.
    Modulus and interval tick bounds must fit 2**nmant in frame precision;
    cumulative counts use signed int64. Pass the returned state unchanged.
    """
    count, time, inertia = map(np.asarray, (count, time, inertia))
    shape, dtype = count.shape, inertia.dtype
    if count.ndim != 2 or count.dtype.kind not in 'iu' or inertia.shape != (*shape, shape[1]):
        raise ValueError('expected integer counts and matching inertia batch')
    if dtype not in (np.float32, np.float64) or time.dtype != dtype or time.shape != shape[:1]:
        raise ValueError('expected one time per environment in inertia precision')

    def integer(value):
        value = np.asarray(value)
        if value.dtype.kind not in 'iu' or np.any(value > np.iinfo(np.int64).max):
            raise ValueError('expected integer encoder data representable in int64')
        return np.broadcast_to(value.astype(np.int64), shape)

    count, modulus, direction, zero = map(integer, (count, modulus, direction, zero))
    exact = 2 ** np.finfo(dtype).nmant
    if np.any((modulus < 2) | (modulus > exact) | (zero < 0) | (zero >= modulus)):
        raise ValueError('invalid modulus or zero code')
    if np.any((direction != 1) & (direction != -1)):
        raise ValueError('direction must be +1 or -1')
    lower, upper = (np.broadcast_to(np.asarray(value, dtype=dtype), shape) for value in (speed_min, speed_max))
    if not np.all(np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)):
        raise ValueError('expected finite ordered speed bounds')
    missing, rezero, enabled = (np.broadcast_to(value, shape) for value in (missing, rezero, enabled))
    if any(mask.dtype != np.bool_ for mask in (missing, rezero, enabled)):
        raise ValueError('expected boolean masks')

    if state is None:
        state = EncoderState(np.zeros_like(count), np.zeros_like(count), zero, np.zeros(shape, dtype),
                             np.zeros(shape, bool), np.zeros(shape, bool))
    for field, kind in zip(state, (np.int64, np.int64, np.int64, dtype, bool, bool), strict=True):
        if field.shape != shape or field.dtype != kind:
            raise ValueError('incompatible encoder state')
    anchored = state.valid & ~rezero
    lost = state.lost & ~rezero
    origin = np.where(rezero, -1, state.zero)
    previous = np.where(anchored, state.time, 0)
    now = time[:, None]
    fresh = ~missing & ~lost & (count >= 0) & (count < modulus) & np.isfinite(now) & (~anchored | (now > previous))
    pair = fresh & anchored
    dt = np.where(pair, now - previous, 1)
    scale = np.where(pair, dt, 0) * modulus.astype(dtype)
    low, high = np.ceil(lower * scale), np.floor(upper * scale)
    if not np.all((np.abs(low) <= exact) & (np.abs(high) <= exact)):
        raise ValueError('interval exceeds exact tick range')
    low, high = low.astype(np.int64), high.astype(np.int64)
    raw = np.where(pair, count, 0) - np.where(pair, state.count, 0)
    delta = low + (direction * raw - low) % modulus
    ambiguous = pair & (delta + modulus <= high)
    infeasible = pair & (delta > high)
    lost |= ambiguous | infeasible
    accepted = fresh & ~lost
    velocity_valid = accepted & anchored
    delta = np.where(velocity_valid, delta, 0)
    turn_step = np.where(velocity_valid, (direction * delta - raw) // modulus, 0)
    turns = np.where(anchored & ~lost, state.turns, 0) + turn_step
    origin = np.where(accepted & (origin == -1), count, origin)
    keep = anchored & ~lost
    history = EncoderState(np.where(accepted, count, np.where(keep, state.count, 0)), turns, origin,
                           np.where(accepted, now, np.where(keep, previous, 0)), keep | accepted, lost)
    if np.any(np.abs(turns) > np.iinfo(np.int64).max // modulus - 1):
        raise ValueError('unwrapped count exceeds int64 range')
    ticks = turns * modulus + (history.count - origin)
    radians = dtype.type(2 * np.pi) / modulus.astype(dtype)
    qpos = np.where(accepted, direction * ticks, 0).astype(dtype) * radians
    qvel = delta.astype(dtype) * radians / dt
    forces = implicit_pd_coupled.step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied,
                                      timestep, force_min, force_max, enabled & velocity_valid)
    return EncoderResult(qpos, qvel, accepted, velocity_valid, ambiguous, infeasible, *forces, history)
