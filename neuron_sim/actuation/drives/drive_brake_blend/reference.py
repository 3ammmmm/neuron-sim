"""Regenerative and friction braking on shared rigid shafts."""

from typing import NamedTuple

import numpy as np


class BlendResult(NamedTuple):
    actuator_force: np.ndarray
    drive_force: np.ndarray
    regen_force: np.ndarray
    friction_force: np.ndarray
    shaft_velocity: np.ndarray
    recovered_energy: np.ndarray
    heat: np.ndarray
    energy: np.ndarray
    unmet_force: np.ndarray


def _ratio(amount, total):
    return np.divide(amount, total, out=np.zeros_like(amount), where=total > 0)


def run(shaft_velocity, inertia, shaft_id, brake_request, speed, brake, friction_limit,
        energy, capacity, charge_limit, dt, *, cutoff=0, efficiency=1, drive_force=0, enabled=True) -> BlendResult:
    """Advance independent shafts (env, shaft) sharing one store per environment.

    Nonnegative brake_request (env, actuator) adds on each shaft and overrides
    all its externally powered, pre-limited drive torques. Drive may start a
    shaft in either direction but must not oppose motion: use brake_request
    for deceleration. Disabled slots contribute neither commands nor capacity.
    Sample the linear (actuator, knot) backdrive curve at initial absolute
    speed, holding the last limit and exiting at or below cutoff. Share each
    mode in proportion to available actuator limits (zero for absent hardware).

    Limit impulse before allocating stored joules pro rata to prospective
    regeneration at the attainable deceleration. Friction fills any gap.
    At saturated friction F solve W = r dt (|v| - (F+r) dt / (2 I))
    for the smaller, non-reversing regenerative torque magnitude r.
    Torques are step averages (N m); unmet_force is the nonnegative shaft
    request left after all limits including stopping. Heat and recovered_energy
    are per-slot J this step, the latter after efficiency. Feed back velocity
    and energy. Storage parameters broadcast to (env,), charge_limit in mean
    electrical W; inertia broadcasts over shafts, cutoff and limits over slots.
    """
    velocity, request = map(np.asarray, (shaft_velocity, brake_request))
    dtype = velocity.dtype
    nenv, nshaft = velocity.shape
    if dtype not in (np.float32, np.float64) or request.dtype != dtype:
        raise ValueError('expected matching float32 or float64 speeds and requests')
    if request.ndim != 2 or request.shape[0] != nenv:
        raise ValueError('expected (env, actuator) requests')
    shaft = np.asarray(shaft_id)
    if shaft.shape != request.shape[1:] or shaft.dtype.kind not in 'iu' or np.any((shaft < 0) | (shaft >= nshaft)):
        raise ValueError('invalid shaft indices')

    def parameter(value, shape):
        array = np.asarray(value, dtype=dtype)
        if not np.isfinite(array).all():
            raise ValueError('expected finite parameters')
        return np.broadcast_to(array, shape)

    dt = parameter(dt, ())
    inertia = parameter(inertia, velocity.shape)
    if dt <= 0 or np.any(inertia <= 0) or not np.isfinite(velocity).all():
        raise ValueError('expected positive dt and inertia and finite velocities')
    energy, capacity, charge_limit, efficiency = (
        parameter(value, (nenv,)) for value in (energy, capacity, charge_limit, efficiency))
    if np.any((energy < 0) | (energy > capacity) | (charge_limit < 0) | (efficiency <= 0) | (efficiency > 1)):
        raise ValueError('invalid store parameters')
    speed, brake = (np.asarray(value, dtype=dtype) for value in (speed, brake))
    if (speed.ndim != 2 or speed.shape[0] != shaft.size or speed.shape[1] < 2 or brake.shape != speed.shape
            or not np.isfinite(speed).all() or np.any(speed[:, 0] != 0) or np.any(np.diff(speed) <= 0)
            or not np.isfinite(brake).all() or np.any(brake < 0)):
        raise ValueError('expected increasing knots from zero and nonnegative finite limits')
    enabled = np.broadcast_to(enabled, request.shape)
    if enabled.dtype != np.bool_:
        raise ValueError('expected boolean enabled')
    cutoff, friction = (parameter(value, request.shape) for value in (cutoff, friction_limit))
    drive = np.where(enabled, parameter(drive_force, request.shape), 0)
    request = np.where(enabled, request, 0)
    if not np.isfinite(request).all() or np.any((request < 0) | (friction < 0) | (cutoff < 0)):
        raise ValueError('expected nonnegative brake requests, limits and cutoff')

    def reduce_slots(values):
        total = np.zeros_like(velocity)
        np.add.at(total, (slice(None), shaft), values)
        return total

    demand = reduce_slots(request)
    drive = np.where(demand[:, shaft] > 0, 0, drive)
    if np.any(drive * velocity[:, shaft] < 0):
        raise ValueError('use brake_request for opposing torque')
    magnitude = np.abs(velocity)
    slot_speed = magnitude[:, shaft]
    row = np.arange(shaft.size)
    left = np.sum(slot_speed[..., None] > speed[:, 1:-1], axis=-1)
    start = speed[row, left]
    fraction = (np.minimum(slot_speed, speed[:, -1]) - start) / (speed[row, left + 1] - start)
    limit = (1 - fraction) * brake[row, left] + fraction * brake[row, left + 1]
    limit = np.where(enabled & (slot_speed > cutoff), limit, 0)
    friction = np.where(enabled, friction, 0)
    motor_max, friction_max = reduce_slots(limit), reduce_slots(friction)
    stop = inertia * magnitude / dt
    target = np.minimum(np.minimum(demand, stop), motor_max + friction_max)
    candidate = np.minimum(target, motor_max)
    mean_speed = magnitude - 0.5 * target * dt / inertia
    potential = candidate * mean_speed * dt
    wanted = potential.sum(axis=1) * efficiency
    budget = np.minimum(capacity - energy, charge_limit * dt)
    scale = np.where(wanted > budget, _ratio(budget, wanted), 1)[:, None]
    regen = candidate * scale

    short = (scale < 1) & (target - regen > friction_max)
    work = np.where(short, potential * scale, 0)
    base = np.where(short, magnitude - 0.5 * friction_max * dt / inertia, 0)
    root = np.sqrt(np.maximum(base**2 - 2 * work / inertia, 0))
    regen = np.where(short, _ratio(2 * work, dt * (base + root)), regen)
    drag = np.where(short, friction_max, target - regen)
    actual = np.where(short, regen + drag, target)
    remaining = np.where(actual >= stop, 0, np.maximum(magnitude - actual * dt / inertia, 0))
    slowed = np.where(remaining == 0, 0, np.sign(velocity) * remaining)
    updated = np.where(demand > 0, slowed, velocity + reduce_slots(drive) * dt / inertia)
    direction = -np.sign(velocity[:, shaft])
    regen_force = direction * regen[:, shaft] * _ratio(limit, motor_max[:, shaft])
    friction_force = direction * drag[:, shaft] * _ratio(friction, friction_max[:, shaft])
    travel = (0.5 * (magnitude + remaining) * dt)[:, shaft]
    recovered = np.abs(regen_force) * travel * efficiency[:, None]
    heat = np.abs(friction_force) * travel
    accepted = np.minimum(wanted, budget)
    end = np.where(accepted >= capacity - energy, capacity, energy + accepted)
    return BlendResult(drive + regen_force + friction_force, drive, regen_force, friction_force,
                       updated, recovered, heat, end, demand - actual)
