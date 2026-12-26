"""Per-environment sample-and-hold control."""

from typing import NamedTuple

import numpy as np


class ClockState(NamedTuple):
    period: np.ndarray
    phase: np.ndarray
    last: np.ndarray
    valid: np.ndarray
    frozen: np.ndarray


class ClockResult(NamedTuple):
    ctrl: np.ndarray
    accepted: np.ndarray
    state: ClockState


def control_clock(action, state: ClockState, *, period=None, active=None, terminated=None, reset_ids=()) -> ClockResult:
    """Sample before each physics step; return controls, sample flags and independent next state.

    action is (nenv, nu) or (nenv, steps, nu). State holds one vector per
    field except last (nenv, nu). Period counts active physics steps; phase
    is the offset within the cycle, zero due now. Initialize with zero last,
    valid and frozen; stagger starts with phases in [0, period).

    Optional period, active and terminated are per row or per row and step.
    A running row adopts the requested period before sampling, keeping its
    offset unless already overdue, in which case it samples immediately.
    Paused rows hold state. Termination freezes before sampling until reset.
    Reset selected rows before the first step, keeping their period only.
    Output holds the latest valid action, or zero before the first sample.
    """
    if action.ndim not in (2, 3) or action.dtype not in (np.float32, np.float64):
        raise ValueError("expected a float32 or float64 action frame or sequence")
    frames = action[:, None, :] if action.ndim == 2 else action
    nenv, steps, nu = frames.shape

    def ticks(values, name, minimum):
        if values.dtype.kind not in "iu" or np.any(values < minimum) or np.any(values > np.iinfo(np.int64).max):
            raise ValueError(f"invalid {name} ticks")
        return values.astype(np.int64)

    def schedule(values, name):
        values = np.asarray(values)
        if values.shape == (nenv,):
            values = np.broadcast_to(values[:, None], (nenv, steps))
        if values.shape != (nenv, steps) or (name != "period" and values.dtype != np.bool_):
            raise ValueError(f"invalid {name} schedule")
        return values

    if any(field.shape != (nenv,) for field in (state.period, state.phase, state.valid, state.frozen)):
        raise ValueError("expected one clock per environment")
    if state.valid.dtype != np.bool_ or state.frozen.dtype != np.bool_:
        raise ValueError("valid and frozen must be boolean")
    if state.last.shape != (nenv, nu) or state.last.dtype != action.dtype:
        raise ValueError("last must match action batch, width and precision")
    cycle = ticks(state.period, "period", 1)
    phase = ticks(state.phase, "phase", 0)
    if np.any(phase >= cycle):
        raise ValueError("phase outside cycle")
    if period is not None:
        period = ticks(schedule(period, "period"), "period", 1)
    if active is not None:
        active = schedule(active, "active")
    if terminated is not None:
        terminated = schedule(terminated, "terminated")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("reset_ids must be a one-dimensional integer sequence")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("reset_ids outside batch")
    ids = ids.astype(np.intp, copy=False)
    last, valid, frozen = state.last.copy(), state.valid.copy(), state.frozen.copy()
    phase[ids] = 0
    last[ids] = 0
    valid[ids] = frozen[ids] = False

    ctrl = np.empty_like(frames)
    accepted = np.empty((nenv, steps), dtype=bool)
    for step in range(steps):
        if terminated is not None:
            frozen |= terminated[:, step]
        running = ~frozen
        if active is not None:
            running &= active[:, step]
        if period is not None:
            cycle[running] = period[running, step]
            phase[phase >= cycle] = 0
        due = running & (phase == 0)
        accepted[:, step] = due
        last[due] = frames[due, step]
        valid |= due
        ctrl[:, step] = np.where(valid[:, None], last, 0)
        phase[running] = (phase[running] + 1) % cycle[running]

    next_state = ClockState(cycle, phase, last, valid, frozen)
    return ClockResult(ctrl.reshape(action.shape), accepted.reshape(action.shape[:-1]), next_state)
