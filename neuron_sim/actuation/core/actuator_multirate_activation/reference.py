"""Integer-clock sample and hold with independent activation intervals."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.core.actuator_second_order import reference as actuator_second_order
from neuron_sim.actuation.drives.drive_lag import reference as drive_lag
from neuron_sim.actuation.pd.implicit_pd_sample_hold.reference import _ticks


class State(NamedTuple):
    time: np.ndarray
    next_sample: np.ndarray
    cursor: np.ndarray
    held_ctrl: np.ndarray
    act: np.ndarray
    act_dot: np.ndarray


class History(NamedTuple):
    start: np.ndarray
    end: np.ndarray
    ctrl: np.ndarray
    act: np.ndarray
    act_dot: np.ndarray
    actuator_force: np.ndarray


class Result(NamedTuple):
    state: State
    actuator_force: np.ndarray
    sample_count: np.ndarray
    history: History


def step(ctrl, period, phase, step_ticks, tick_seconds, ctrlrange, actrange, gain, bias, *,
         tau_rise=None, tau_release=None, omega=None, damping=None, state=None, reset_ids=()):
    """Advance [time, time + step_ticks); an event at the right end waits.

    ctrl[env, k, drive] is the kth command since local reset, sampled once
    at phase + k * period. Supply the bank through the last due command.
    Period and phase broadcast to (nenv, nu); step_ticks is scalar or (nenv,).
    Keep the schedule and seconds per tick fixed between resets. Pass state
    back unchanged. Reset rows restart at clipped zero, at rest, cursor zero.

    Use either (tau_rise, tau_release) or (omega, damping), with (nu,) drive
    parameters and (nu, 2) bounds. First-order act_dot is unused (zero).
    History is (nenv, interval, nu): held input and projected end state/force
    for each positive-duration interval, padded with -1 ticks and zero values.
    """
    ctrl = np.asarray(ctrl)
    dtype = ctrl.dtype
    if ctrl.ndim != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('Expected float32 or float64 (nenv, ncommand, nu) ctrl')
    nenv, capacity, nu = ctrl.shape
    shape = (nenv, nu)
    period, phase = (_ticks(value, shape) for value in (period, phase))
    ticks = _ticks(step_ticks, (nenv,))
    seconds = np.asarray(tick_seconds, dtype=dtype)
    if np.any(period <= phase) or np.any(ticks == 0) or seconds.ndim or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('Expected phase < period and positive step duration')
    second = omega is not None or damping is not None
    params = (omega, damping) if second else (tau_rise, tau_release)
    if any(value is None for value in params) or (second and (tau_rise is not None or tau_release is not None)):
        raise ValueError('Supply exactly one complete pair of response parameters')
    params = tuple(np.asarray(value, dtype=dtype) for value in (*params, gain, bias))
    if any(value.shape != (nu,) for value in params):
        raise ValueError('Expected (nu,) drive parameters')
    rate, decay, gain, bias = params
    ctrlrange, actrange = (np.asarray(bounds, dtype=dtype) for bounds in (ctrlrange, actrange))
    for bounds in (ctrlrange, actrange):
        if bounds.shape != (nu, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError('Expected finite ordered (nu, 2) bounds')

    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu') or np.any(ids < 0) or np.any(ids >= nenv):
        raise ValueError('Invalid reset_ids')
    reset = np.full(nenv, state is None)
    reset[ids.astype(np.intp)] = True
    if state is None:
        now = np.zeros(nenv, np.int64)
        event = phase.copy()
        cursor = np.zeros(shape, np.int64)
        held, act, speed = (np.zeros(shape, dtype) for _ in range(3))
    else:
        now, event, cursor, held, act, speed = (value.copy() for value in state)
        if now.shape != (nenv,) or any(value.shape != shape for value in state[1:]):
            raise ValueError('State shape mismatch')
        if any(value.dtype != np.int64 for value in state[:3]) or any(value.dtype != dtype for value in state[3:]):
            raise ValueError('State precision mismatch')
        now[reset] = cursor[reset] = speed[reset] = 0
        event[reset] = phase[reset]
    held[reset] = np.clip(dtype.type(0), *ctrlrange.T)
    act[reset] = np.clip(dtype.type(0), *actrange.T)
    stop = now + ticks
    if np.any(stop <= now) or np.any(now < 0) or np.any(event < now[:, None]) or np.any(cursor < 0):
        raise ValueError('Invalid clock or overflow')
    count = np.maximum(0, (stop[:, None] - 1 - event) // period + 1)
    if np.any((count > 0) & (cursor > capacity - count)):
        raise ValueError('Missing due command')
    intervals = count + (event > now[:, None])
    size = (nenv, intervals.max(initial=0), nu)
    history = History(np.full(size, -1, np.int64), np.full(size, -1, np.int64),
                      *(np.zeros(size, dtype) for _ in range(4)))
    start = np.broadcast_to(now[:, None], shape).copy()
    force = np.zeros(shape, dtype)
    for slot in range(size[1]):
        due = (start == event) & (start < stop[:, None])
        rows, drives = np.nonzero(due)
        command = ctrl[rows, cursor[due], drives]
        held[due] = np.clip(command, *ctrlrange[drives].T)
        cursor[due] += 1
        event[due] += period[due]
        if np.any(event[due] <= start[due]):
            raise ValueError('Sample clock overflow')
        end = np.minimum(event, stop[:, None])
        duration = end - start
        active = duration > 0
        for length in np.unique(duration[active]):
            mask = duration == length
            drives = np.nonzero(mask)[1]
            dt = dtype.type(length) * seconds
            position, target = act[mask][None], held[mask][None]
            if second:
                result = actuator_second_order.run(
                    position, speed[mask][None], target, dt, rate[drives], decay[drives], actrange[drives],
                    gain[drives], bias[drives], np.empty((*position.shape, 0), dtype))
                speed[mask] = result.act_dot[0]
            else:
                result = drive_lag.run(position, target, dt, rate[drives], decay[drives], ctrlrange[drives],
                                       actrange[drives], gain[drives], bias[drives])
            act[mask] = result.act[0]
            force[mask] = result.actuator_force[0]
        for field, value in zip(history, (start, end, held, act, speed, force), strict=True):
            field[:, slot][active] = value[active]
        start = end
    return Result(State(stop, event, cursor, held, act, speed), force, count, history)
