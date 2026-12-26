"""Local time scaling for a batch of coupled scalar joint paths."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.pd_target_shaping.reference import _approach


class StepResult(NamedTuple):
    acceleration_min: np.ndarray
    acceleration_max: np.ndarray
    feasible: np.ndarray
    phase: np.ndarray
    speed: np.ndarray
    acceleration: np.ndarray
    target_qpos: np.ndarray
    target_qvel: np.ndarray
    target_qacc: np.ndarray
    qfrc_inverse: np.ndarray
    history: tuple[np.ndarray, np.ndarray]


def _interval(slope, offset, lower, upper, enabled):
    """Intersect lower <= slope * x + offset <= upper, including constant rows."""
    moving = enabled & (slope != 0)
    divisor = np.where(moving, slope, 1)
    first = (lower - offset) / divisor
    last = (upper - offset) / divisor
    invalid = enabled & ~moving & ((offset < lower) | (offset > upper))
    infinity = slope.dtype.type(np.inf)
    constant = np.where(invalid, infinity, -infinity)
    low = np.where(moving, np.minimum(first, last), constant)
    high = np.where(moving, np.maximum(first, last), -constant)
    return low.max(axis=1), high.min(axis=1)


def step(inertia, qpos, tangent, curvature, qfrc_bias, phase, speed, endpoint, timestep,
         velocity_min, velocity_max, force_min, force_max, *, enabled=True):
    """Advance a single signed phase per environment toward endpoint.

    inertia is a finite symmetric positive definite (nenv, nv, nv) batch.
    Phase, speed, endpoint and timestep broadcast to (nenv,), joint inputs to
    (nenv, nv). Supply q, dq/dphase, d²q/dphase² at the incoming phase.
    Bound the new speed at this tangent and inverse dynamics at the incoming
    speed. Advance phase semi-implicitly and evaluate the local quadratic
    position. Refresh path data at the returned (phase, speed) history.

    The reported acceleration interval precedes endpoint planning. Assume
    current torque authority persists for discrete braking. If stopping late,
    use maximum available braking; never commit a step across the endpoint.
    Disabled coordinates are fixed, with no requested force. An empty interval,
    impossible crossing guard or fully disabled row holds history and position
    and issues no joint commands (feasible=False).
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if dtype not in (np.float32, np.float64) or inertia.ndim != 3 or not inertia.shape[1]:
        raise ValueError('Expected a nonempty float32/64 inertia batch')
    if not np.array_equal(inertia, inertia.swapaxes(1, 2)) or not np.isfinite(inertia).all():
        raise ValueError('Expected finite symmetric inertia')
    shape = inertia.shape[:2]
    enabled = np.broadcast_to(enabled, shape)
    if enabled.dtype != np.bool_:
        raise ValueError('Expected a boolean mask')

    def batch(value, size):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), size)
        if not np.isfinite(array).all():
            raise ValueError('Expected finite path data and limits')
        return array

    phase, speed, endpoint, dt = (batch(value, shape[:1]) for value in (phase, speed, endpoint, timestep))
    qpos, tangent, curvature, bias, vmin, vmax, fmin, fmax = (
        batch(value, shape) for value in (qpos, tangent, curvature, qfrc_bias,
                                          velocity_min, velocity_max, force_min, force_max))
    if np.any(dt <= 0) or np.any((vmin > vmax) | (fmin > fmax)):
        raise ValueError('Expected positive timestep and ordered bounds')

    tangent = np.where(enabled, tangent, 0)
    curvature = np.where(enabled, curvature, 0)
    normal = curvature * speed[:, None] ** 2
    slope = (inertia @ tangent[..., None])[..., 0]
    offset = (inertia @ normal[..., None])[..., 0] + bias
    amin, amax = _interval(slope, offset, fmin, fmax, enabled)
    slow, fast = _interval(tangent, 0, vmin, vmax, enabled)
    lower = np.maximum(amin, (slow - speed) / dt)
    upper = np.minimum(amax, (fast - speed) / dt)

    error = endpoint - phase
    desired = _approach(error, dt, np.where(np.isfinite(amin), np.minimum(amin, 0), 0),
                        np.where(np.isfinite(amax), np.maximum(amax, 0), 0))
    next_speed = np.clip(desired, np.maximum(slow, speed + dt * amin), np.minimum(fast, speed + dt * amax))
    advanced = np.where(next_speed == error / dt, endpoint, phase + dt * next_speed)
    roundoff = 4 * np.finfo(dtype).eps
    scale = np.maximum(np.abs(phase), np.abs(endpoint)) + dt * (1 + np.abs(speed))
    near = (np.abs(advanced - endpoint) <= roundoff * scale) & (np.abs(next_speed) < np.abs(speed))
    crossed = np.where(error > 0, advanced > endpoint, advanced < endpoint)
    advanced = np.where(crossed & near, endpoint, advanced)
    stopped = (error == 0) & ((next_speed == 0) | near) & (slow <= 0) & (fast >= 0)
    next_speed = np.where(stopped, 0, next_speed)
    advanced = np.where(stopped, endpoint, advanced)
    safe = np.where(error > 0, advanced <= endpoint, np.where(error < 0, advanced >= endpoint, stopped))
    feasible = enabled.any(axis=1) & (lower <= upper) & safe
    next_speed = np.where(feasible, next_speed, speed)
    accel = np.where(feasible, np.clip((next_speed - speed) / dt, lower, upper), 0)
    next_phase = np.where(feasible, advanced, phase)
    delta = (next_phase - phase)[:, None]
    position = qpos + delta * (tangent + 0.5 * curvature * delta)
    velocity = np.where(feasible[:, None], tangent * next_speed[:, None], 0)
    acceleration = np.where(feasible[:, None], tangent * accel[:, None] + normal, 0)
    force = np.where(feasible[:, None] & enabled, (inertia @ acceleration[..., None])[..., 0] + bias, 0)
    return StepResult(lower, upper, feasible, next_phase, next_speed, accel, position, velocity,
                      acceleration, force, (next_phase.copy(), next_speed.copy()))
