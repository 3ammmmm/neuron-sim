"""Directional stopping reserves for coupled implicit joint drives."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled import reference as implicit_pd_coupled


class StepResult(NamedTuple):
    stopping_lower: np.ndarray
    stopping_upper: np.ndarray
    velocity_min: np.ndarray
    velocity_max: np.ndarray
    target_qpos: np.ndarray
    target_qvel: np.ndarray
    limited: np.ndarray
    infeasible: np.ndarray
    actuator_force: np.ndarray
    qvel: np.ndarray


def _reserve(travel, approaching, brake):
    speed = np.maximum(approaching, 0)
    distance = np.divide(speed * speed, 2 * brake, out=np.zeros_like(speed), where=brake > 0)
    distance = np.where((brake == 0) & (speed > 0), np.inf, distance)
    return distance, np.sqrt(2 * brake * np.maximum(travel - distance, 0))


def step(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
         lower, upper, brake_lower, brake_upper, *, velocity_min=-np.inf, velocity_max=np.inf,
         force_min=-np.inf, force_max=np.inf, enabled=True, no_response=False) -> StepResult:
    """Shape targets, then apply implicit_pd_coupled.step with its batch conventions.

    Each nonnegative brake magnitude stops motion toward the named endpoint.
    Reserve the current approach's stopping distance before budgeting travel
    for the requested speed. Exhausted travel or zero braking forbids further
    approach, not retreat. Project the requested speed interval onto this
    envelope: disjoint intervals collapse to the nearest envelope endpoint.
    infeasible marks that conflict; limited marks either target changing.

    Position targets stay within travel. Neither target bounds nor force
    limits clamp actual velocity. no_response fixes velocity and removes the
    axis from both solves; disabled drives alone still allow passive motion.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if dtype not in (np.float32, np.float64) or inertia.ndim != 3 or inertia.shape[1] != inertia.shape[2]:
        raise ValueError('Expected a float32/64 batch of square inertia matrices')
    shape = inertia.shape[:2]
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim == 1:
        dt = dt[:, None]
    if not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError('Expected finite positive timestep')
    enabled, no_response = (np.broadcast_to(mask, shape) for mask in (enabled, no_response))
    if enabled.dtype != np.bool_ or no_response.dtype != np.bool_:
        raise ValueError('Expected boolean drive and response masks')
    fields = qpos, qvel, target_qpos, target_qvel, lower, upper, brake_lower, brake_upper, velocity_min, velocity_max
    qpos, qvel, target_qpos, target_qvel, lower, upper, brake_lower, brake_upper, vmin, vmax = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape) for value in fields
    )
    if not all(np.isfinite(value).all() for value in (qpos, qvel, target_qpos, target_qvel, lower, upper,
                                                      brake_lower, brake_upper)):
        raise ValueError('Expected finite states, targets, travel and braking')
    if not np.all((lower <= upper) & (vmin <= vmax) & (brake_lower >= 0) & (brake_upper >= 0)):
        raise ValueError('Expected ordered bounds and nonnegative braking')

    stop_low, speed_low = _reserve(qpos - lower, -qvel, brake_lower)
    stop_high, speed_high = _reserve(upper - qpos, qvel, brake_upper)
    infeasible = (vmin > speed_high) | (vmax < -speed_low)
    low = np.clip(vmin, -speed_low, speed_high)
    high = np.clip(vmax, -speed_low, speed_high)
    position = np.clip(target_qpos, lower, upper)
    velocity = np.clip(target_qvel, low, high)
    limited = (position != target_qpos) | (velocity != target_qvel)

    mass = np.where(no_response[:, :, None] | no_response[:, None, :], 0, inertia)
    axes = np.arange(shape[1])
    mass[:, axes, axes] += no_response
    load = np.where(no_response, 0, np.asarray(qfrc_applied, dtype=dtype))
    _, force, qacc = implicit_pd_coupled.step(
        mass, qpos, qvel, position, velocity, kp, kd, load, dt, force_min, force_max, enabled & ~no_response,
    )
    next_velocity = np.where(no_response, qvel, qvel + dt * qacc)
    return StepResult(stop_low, stop_high, low, high, position, velocity, limited, infeasible, force, next_velocity)
