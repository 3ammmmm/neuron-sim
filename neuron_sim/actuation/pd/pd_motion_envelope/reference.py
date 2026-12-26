"""One-step joint travel planning followed by coupled implicit PD."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled import reference as implicit_pd_coupled


class StepResult(NamedTuple):
    feasible: np.ndarray
    target_qpos: np.ndarray
    target_qvel: np.ndarray
    history: tuple[np.ndarray, np.ndarray]
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray


def step(inertia, qpos, qvel, desired_qpos, desired_qvel, previous_qpos, previous_qvel,
         kp, kd, timestep, lower, upper, velocity_min, velocity_max, acceleration_min,
         acceleration_max, position_rate, velocity_rate, *, position_weight=1, velocity_weight=1,
         force_min=-np.inf, force_max=np.inf, qfrc_applied=0) -> StepResult:
    """Project each command onto a segment, then advance the actual system.

    Inertia is an SPD (nenv, nv, nv) float32/64 batch. Timestep is scalar or
    per environment; joint fields broadcast to (nenv, nv). For measured q, v
    and step h, candidates are (q + h*u, u) with acceleration (u - v)/h.
    Position and velocity rates bound absolute changes per second from the
    last submitted pair, not from the measurement or the last request.

    Minimize the weighted sum of squared position and velocity errors. On
    an empty intersection hold both previous commands and report False;
    feedback still tracks that pair. Pass history as previous_qpos/qvel
    next time. Travel bounds constrain targets, not the physical response.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if dtype not in (np.float32, np.float64) or inertia.ndim != 3 or inertia.shape[1] != inertia.shape[2]:
        raise ValueError('Expected a square float32/64 inertia batch')
    shape = inertia.shape[:2]
    dt = np.asarray(timestep, dtype=dtype)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    if not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError('Expected finite positive timestep')

    fields = (qpos, qvel, desired_qpos, desired_qvel, previous_qpos, previous_qvel,
              lower, upper, velocity_min, velocity_max, acceleration_min, acceleration_max,
              position_rate, velocity_rate, position_weight, velocity_weight)
    values = tuple(np.broadcast_to(np.asarray(field, dtype=dtype), shape) for field in fields)
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError('Expected finite planning inputs')
    (qpos, qvel, desired_qpos, desired_qvel, previous_qpos, previous_qvel, lower, upper,
     vmin, vmax, amin, amax, position_rate, velocity_rate, wp, wv) = values
    if np.any((lower > upper) | (vmin > vmax) | (amin > amax)):
        raise ValueError('Expected ordered motion bounds')
    if np.any((position_rate < 0) | (velocity_rate < 0)):
        raise ValueError('Expected nonnegative command rates')
    if np.any((wp < 0) | (wv < 0) | ((wp == 0) & (wv == 0))):
        raise ValueError('Expected nonnegative weights with positive sum')

    pos_min = np.maximum(lower, previous_qpos - dt * position_rate)
    pos_max = np.minimum(upper, previous_qpos + dt * position_rate)
    low = np.maximum.reduce(((pos_min - qpos) / dt, vmin, qvel + dt * amin, previous_qvel - dt * velocity_rate))
    high = np.minimum.reduce(((pos_max - qpos) / dt, vmax, qvel + dt * amax, previous_qvel + dt * velocity_rate))
    feasible = low <= high
    optimum = (wp * dt * (desired_qpos - qpos) + wv * desired_qvel) / (wp * dt * dt + wv)
    target_qvel = np.where(feasible, np.clip(optimum, low, high), previous_qvel)
    target_qpos = np.where(feasible, np.clip(qpos + dt * target_qvel, pos_min, pos_max), previous_qpos)
    raw, force, qacc = implicit_pd_coupled.step(
        inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, dt, force_min, force_max,
    )
    velocity = qvel + dt * qacc
    history = target_qpos.copy(), target_qvel.copy()
    return StepResult(feasible, target_qpos, target_qvel, history, raw, force, qacc, qpos + dt * velocity, velocity)
