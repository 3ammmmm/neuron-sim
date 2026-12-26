"""History-based revolute joint targets with coupled implicit feedback."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled import reference as implicit_pd_coupled


class Phase(NamedTuple):
    angle: np.ndarray
    turns: np.ndarray
    direction: np.ndarray


class History(NamedTuple):
    measured: Phase
    command: Phase
    direction: np.ndarray
    valid: np.ndarray


class StepResult(NamedTuple):
    qpos: np.ndarray
    target_qpos: np.ndarray
    target_turns: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray
    history: History


def _nearest(delta, period, direction):
    half = period / 2
    back = (delta > half) | ((delta == half) & (direction < 0))
    forward = (delta < -half) | ((delta == -half) & (direction > 0))
    return forward.astype(np.int64) - back.astype(np.int64)


def _remember(delta, direction):
    return np.where(delta == 0, direction, np.sign(delta)).astype(np.int8)


def _advance(value, period, previous, keep):
    angle = np.fmod(value, period)
    angle = np.where(angle >= period / 2, angle - period, angle)
    angle = np.where(angle < -period / 2, angle + period, angle)
    direction = np.where(keep, previous.direction, 1)
    delta = angle - np.where(keep, previous.angle, angle)
    shift = _nearest(delta, period, direction)
    turns = np.where(keep, previous.turns, 0) + shift
    return Phase(angle, turns, _remember(delta + shift.astype(angle.dtype) * period, direction))


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         *, history=None, shortest=True, turns=0, period=2 * np.pi, reset=False,
         force_min=-np.inf, force_max=np.inf, enabled=True):
    """Track sampled phases; feed history and the returned end velocity into the next step.

    Shapes follow implicit_pd_coupled.step. Masks, integer turns and fixed positive
    periods broadcast to (nenv, nv). Reset (or invalid history) starts both streams
    in [-period/2, period/2), at turn zero, and processes this sample immediately.
    Each stream takes the nearest lift from its last sample; exact half steps reuse
    its last nonzero direction (initially positive). Faster motion is ambiguous.

    Shortest selects the lift nearest the measurement, breaking ties by the last
    nonzero tracking error. Otherwise turns is a signed offset from the continuous
    command, not an increment per frame. Mode changes and disabled drives preserve
    sampling. target_turns includes the chosen offset. qpos is the current lifted
    measurement; qvel is advanced using the clipped forces and external loads.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if inertia.ndim != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('Expected a float32 or float64 inertia batch')
    shape = inertia.shape[:2]
    qpos, target_qpos, qvel, period = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape) for value in (qpos, target_qpos, qvel, period)
    )
    if not all(np.isfinite(value).all() for value in (qpos, target_qpos, period)) or np.any(period <= 0):
        raise ValueError('Expected finite phases and finite positive periods')
    shortest, reset, enabled, turns = (np.broadcast_to(value, shape) for value in (shortest, reset, enabled, turns))
    if any(mask.dtype != np.bool_ for mask in (shortest, reset, enabled)) or turns.dtype.kind not in 'iu':
        raise ValueError('Expected boolean masks and integer turn counts')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim == 1:
        dt = dt[:, None]
    if not np.isfinite(dt).all():
        raise ValueError('Expected finite timestep')
    if history is None:
        initial = Phase(qpos, np.zeros(shape, np.int64), np.ones(shape, np.int8))
        history = History(initial, initial, initial.direction, np.zeros(shape, bool))
    keep = history.valid & ~reset
    measured = _advance(qpos, period, history.measured, keep)
    command = _advance(target_qpos, period, history.command, keep)
    direction = np.where(keep, history.direction, 1)
    delta = command.angle - measured.angle
    nearest = measured.turns + _nearest(delta, period, direction)
    target_turns = np.where(shortest, nearest, command.turns + turns.astype(np.int64))
    error = delta + (target_turns - measured.turns).astype(dtype) * period
    history = History(measured, command, _remember(error, direction), np.ones(shape, bool))
    position = measured.angle + measured.turns.astype(dtype) * period
    target = command.angle + target_turns.astype(dtype) * period
    unlimited, force, qacc = implicit_pd_coupled.step(
        inertia, 0, qvel, error, target_qvel, kp, kd, qfrc_applied, dt, force_min, force_max, enabled,
    )
    return StepResult(position, target, target_turns, unlimited, force, qacc, qvel + dt * qacc, history)
