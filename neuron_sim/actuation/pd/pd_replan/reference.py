"""Continuous quintic references for coupled implicit joint drives."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.pd_inverse_feedforward import reference as pd_inverse_feedforward

State = tuple[np.ndarray, np.ndarray, np.ndarray]


class History(NamedTuple):
    start: State
    goal: State
    duration: np.ndarray
    elapsed: np.ndarray
    current: State


class StepResult(NamedTuple):
    target_qpos: np.ndarray
    target_qvel: np.ndarray
    target_qacc: np.ndarray
    feedforward_force: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    history: History


def _sample(start, goal, duration, elapsed):
    """Evaluate quintic Hermite bases and their first two time derivatives."""
    done = elapsed >= duration
    span = np.where(done, 1, duration)
    phase = np.where(done, 0, elapsed) / span
    rest = 1 - phase
    product = phase * rest
    pos, vel, acc = start
    end_pos, end_vel, end_acc = goal
    delta = end_pos - pos
    position = (pos + delta * phase**3 * (1 + rest * (3 + 6 * rest))
                + span * product * (vel * rest**2 * (1 + 3 * phase) - end_vel * phase**2 * (1 + 3 * rest))
                + 0.5 * span**2 * product**2 * (acc * rest + end_acc * phase))
    velocity = (30 * product**2 * delta / span
                + vel * rest**2 * (1 + phase * (2 - 15 * phase))
                + end_vel * phase**2 * (1 + rest * (2 - 15 * rest))
                + 0.5 * span * product * (acc * rest * (2 - 5 * phase) - end_acc * phase * (2 - 5 * rest)))
    acceleration = (60 * product * (rest - phase) * delta / span**2
                    + 12 * product * (end_vel * (3 - 5 * rest) - vel * (3 - 5 * phase)) / span
                    + acc * rest * (1 + phase * (10 * phase - 8))
                    + end_acc * phase * (1 + rest * (10 * rest - 8)))
    sample = position, velocity, acceleration
    return tuple(np.where(done, end, value) for end, value in zip(goal, sample, strict=True))


def step(inertia, qpos, qvel, history, goal_qpos, goal_qvel, goal_qacc, duration, kp, kd, timestep,
         *, force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_bias=0, qfrc_applied=0):
    """Advance the reference once, then track it with implicit end-state feedback.

    Initially pass (reference position, velocity, acceleration) as history;
    subsequently pass the returned History. A change to any endpoint value
    or total duration restarts that axis at the committed reference, not the
    measured state. At or beyond arrival (including zero duration), latch
    all three endpoint values. Disabling a drive does not pause its clock.

    Inertia is SPD (nenv, nv, nv), float32 or float64. Timestep is scalar
    or per environment. Duration and states broadcast to (nenv, nv); use
    (nenv, 1) for a shared duration within each environment.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if dtype not in (np.float32, np.float64) or inertia.ndim != 3:
        raise ValueError('Expected a floating inertia batch')
    shape = inertia.shape[:2]

    def field(value):
        result = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.isfinite(result).all():
            raise ValueError('Expected finite trajectory data')
        return result

    dt = np.asarray(timestep, dtype=dtype)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    duration = field(duration).copy()
    if not np.isfinite(dt).all() or np.any(dt <= 0) or np.any(duration < 0):
        raise ValueError('Expected positive timestep and nonnegative duration')
    goal = tuple(field(value).copy() for value in (goal_qpos, goal_qvel, goal_qacc))
    if isinstance(history, History):
        changed = duration != history.duration
        for new, old in zip(goal, history.goal, strict=True):
            changed |= new != old
        start = tuple(np.where(changed, current, old) for current, old in
                      zip(history.current, history.start, strict=True))
        elapsed = np.where(changed, 0, history.elapsed)
    else:
        start = tuple(field(value).copy() for value in history)
        elapsed = np.zeros_like(duration)
    elapsed = np.minimum(duration, elapsed + dt)
    targets = _sample(start, goal, duration, elapsed)
    forces = pd_inverse_feedforward.step(inertia, qfrc_bias, qpos, qvel, *targets, kp, kd, dt,
                                         force_min, force_max, enabled, qfrc_applied=qfrc_applied)
    committed = History(start, goal, duration, elapsed, tuple(value.copy() for value in targets))
    return StepResult(*targets, *forces[:4], committed)
