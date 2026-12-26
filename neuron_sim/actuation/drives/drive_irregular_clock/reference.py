"""Event-driven zero-order hold on irregular clocks."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.core.actuator_second_order.reference import _transition


class IrregularClockState(NamedTuple):
    time: np.ndarray
    ctrl: np.ndarray
    act: np.ndarray
    act_dot: np.ndarray
    event_time: np.ndarray
    event_ctrl: np.ndarray
    count: np.ndarray


def run(state: IrregularClockState, timestep, *, tau=None, omega=None, damping=None,
        reset=False) -> IrregularClockState:
    """Return a fresh state after scalar or per-environment nonnegative timestep.

    time and integer count are (nenv,), ctrl, act and act_dot (nenv, nu).
    Append absolute times and complete commands to the valid prefix of
    event_time (nenv, capacity) and event_ctrl (nenv, capacity, nu), updating
    count before calling. Future events return sorted with zero padding.
    Drop events before time; process both endpoints, last input wins ties.
    An end event changes only ctrl. Boolean reset (nenv,) clears the entire
    row's queue, command and dynamics before advancing the absolute clock.

    Supply positive tau for a' = (ctrl - a)/tau (act_dot unused, returned
    zero), or positive omega and nonnegative damping for
    a'' = omega² (ctrl - a) - 2 damping omega a'. Parameters are (nu,).
    All floating arrays use the same precision as act.
    """
    time, ctrl, act, act_dot, event_time, event_ctrl, count = state
    dtype = act.dtype
    if act.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 (nenv, nu) act')
    nenv, nu = act.shape
    if event_time.ndim != 2 or event_time.shape[0] != nenv or event_ctrl.shape != (*event_time.shape, nu):
        raise ValueError('invalid event buffers')
    if count.shape != (nenv,) or count.dtype.kind not in 'iu' or np.any((count < 0) | (count > event_time.shape[1])):
        raise ValueError('invalid event count')
    if time.shape != (nenv,) or ctrl.shape != act.shape or act_dot.shape != act.shape:
        raise ValueError('invalid state shape')
    if any(value.dtype != dtype for value in (time, ctrl, act_dot, event_time, event_ctrl)):
        raise ValueError('inconsistent state precision')
    params = (omega, damping) if tau is None else (tau,)
    if tau is not None and (omega is not None or damping is not None):
        raise ValueError('choose only one activation model')
    for param in params:
        if param is None or param.shape != (nu,) or param.dtype != dtype or not np.isfinite(param).all():
            raise ValueError('expected finite (nu,) parameters in act precision')
    if np.any(params[0] <= 0) or (damping is not None and np.any(damping < 0)):
        raise ValueError('invalid response parameters')
    reset = np.broadcast_to(reset, (nenv,))
    if reset.dtype != np.bool_:
        raise ValueError('expected boolean reset')
    dt = np.broadcast_to(np.asarray(timestep, dtype=dtype), (nenv,))
    end = time + dt
    if np.any(dt < 0) or not np.isfinite(end).all():
        raise ValueError('invalid clock or timestep')

    command = ctrl.copy()
    position = act.copy()
    velocity = act_dot.copy() if tau is None else np.zeros_like(act)
    command[reset] = position[reset] = velocity[reset] = 0
    pending_time = np.zeros_like(event_time)
    pending_ctrl = np.zeros_like(event_ctrl)
    remaining = np.zeros_like(count)
    for env in range(nenv):
        if reset[env]:
            continue
        times = event_time[env, :count[env]]
        if not np.isfinite(times).all():
            raise ValueError('nonfinite event time')
        order = np.argsort(times, kind='stable')
        ordered = times[order]
        first = ordered.searchsorted(time[env])
        stop = ordered.searchsorted(end[env], side='right')
        future = order[stop:]
        remaining[env] = future.size
        pending_time[env, :future.size] = times[future]
        pending_ctrl[env, :future.size] = event_ctrl[env, future]

        cursor = time[env]
        for index in range(first, stop + 1):
            boundary = ordered[index] if index < stop else end[env]
            duration = boundary - cursor
            if duration > 0:
                offset = position[env] - command[env]
                if tau is not None:
                    position[env] += offset * np.expm1(-duration / tau)
                else:
                    pp, pv, vp, vv = _transition(omega, damping, duration)
                    position[env] = command[env] + pp * offset + pv * velocity[env]
                    velocity[env] = vp * offset + vv * velocity[env]
            if index < stop:
                command[env] = event_ctrl[env, order[index]]
            cursor = boundary
    return IrregularClockState(end, command, position, velocity, pending_time, pending_ctrl, remaining)
