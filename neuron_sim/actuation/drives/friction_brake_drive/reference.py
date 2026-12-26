"""Batched friction brakes with one stopping budget per independent shaft."""

from typing import NamedTuple

import numpy as np


class BrakeResult(NamedTuple):
    available_torque: np.ndarray
    impulse: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    shaft_velocity: np.ndarray
    heat: np.ndarray
    dissipated_energy: np.ndarray
    temperature: np.ndarray


def run(actuator_moment, shaft_id, shaft_velocity, inertia, request, max_torque, temperature,
        dt, ambient, capacity, conductance, onset, cutoff, *, dissipated_energy=0, enabled=True) -> BrakeResult:
    """Advance by scalar dt (s), returning new state without mutating inputs.

    shaft_velocity (env, shaft) in rad/s, request and temperature (env, brake)
    and actuator_moment (env, brake, dof) share float32 or float64. shaft_id
    maps each brake to one shaft; inertia (kg m²) broadcasts over shafts.
    Other parameters broadcast over brakes. Nonnegative torque requests (N m)
    are capped by max_torque faded linearly from onset to cutoff at entry.
    Brakes share the stopping impulse in proportion to these capped requests.
    impulse is signed; actuator_force is the average torque over the full step.

    heat is this step's kinetic energy loss share (J); dissipated_energy is
    the running total before cooling. Integrate constant mean heating power
    with capacity (J/K) and conductance (W/K) to ambient. Feed back velocity,
    temperature and dissipated_energy. Zero request allows cooling; disabled
    brakes freeze history. A zero duration commits no force or state change.
    """
    moment, velocity, request, temperature = map(np.asarray, (actuator_moment, shaft_velocity, request, temperature))
    dtype = velocity.dtype
    if dtype not in (np.float32, np.float64) or any(arr.dtype != dtype for arr in (moment, request, temperature)):
        raise ValueError('expected matching float32 or float64 arrays')
    nenv, nshaft = velocity.shape
    shape = request.shape
    if (request.ndim != 2 or shape[0] != nenv or temperature.shape != shape
            or moment.ndim != 3 or moment.shape[:2] != shape):
        raise ValueError('inconsistent brake shapes')
    shaft = np.asarray(shaft_id)
    if shaft.shape != shape[1:] or shaft.dtype.kind not in 'iu' or np.any(shaft < 0) or np.any(shaft >= nshaft):
        raise ValueError('expected one valid shaft index per brake')
    enabled = np.broadcast_to(enabled, shape)
    if enabled.dtype != np.bool_:
        raise ValueError('expected boolean enabled')
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar dt')
    inertia = np.broadcast_to(np.asarray(inertia, dtype=dtype), velocity.shape)
    if not np.isfinite(velocity).all() or not np.isfinite(inertia).all() or np.any(inertia <= 0):
        raise ValueError('expected finite shaft speeds and positive finite inertia')

    def parameter(value):
        array = np.asarray(value, dtype=dtype)
        if not np.isfinite(array).all():
            raise ValueError('expected finite brake parameters')
        return np.broadcast_to(array, shape)

    limit, ambient, capacity, conductance, onset, cutoff = map(
        parameter, (max_torque, ambient, capacity, conductance, onset, cutoff))
    if np.any((limit < 0) | (capacity <= 0) | (conductance < 0) | (onset >= cutoff)):
        raise ValueError('invalid torque limit or thermal parameters')
    history = np.broadcast_to(np.asarray(dissipated_energy, dtype=dtype), shape)
    start = np.where(enabled, temperature, ambient)
    demand = np.where(enabled, request, 0)
    moment = np.where(enabled[..., None], moment, 0)
    if (not all(np.isfinite(arr).all() for arr in (start, demand, moment, history[enabled]))
            or np.any(demand < 0) or np.any(history[enabled] < 0)):
        raise ValueError('expected finite active state and nonnegative requests and dissipated energy')

    fade = np.clip((cutoff - start) / (cutoff - onset), 0, 1)
    available = np.minimum(demand, limit * fade)
    total = np.zeros_like(velocity)
    np.add.at(total, (slice(None), shaft), available)
    speed = np.abs(velocity)
    stop = inertia * speed
    budget = np.minimum(total * dt, stop)
    remaining = np.where(budget >= stop, 0, np.maximum(speed - budget / inertia, 0))
    updated = np.where(budget > 0, np.sign(velocity) * remaining, velocity)
    updated = np.where((budget > 0) & (remaining == 0), 0, updated)
    requested = total[:, shaft]
    share = np.divide(available, requested, out=np.zeros_like(available), where=requested > 0)
    magnitude = share * budget[:, shaft]
    impulse = np.where(magnitude > 0, -np.sign(velocity[:, shaft]) * magnitude, 0)
    force = impulse / dt if dt else np.zeros_like(impulse)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]

    heat = magnitude * (0.5 * (speed + remaining))[:, shaft]
    decay = conductance * dt / capacity
    fraction = -np.expm1(-decay)
    gain = np.divide(fraction, decay, out=np.ones_like(decay), where=decay > 0)
    end = start + (ambient - start) * fraction + heat / capacity * gain
    advance = enabled & (dt > 0)
    return BrakeResult(available, impulse, force, load, updated, heat, np.where(advance, history + heat, history),
                       np.where(advance, end, temperature))
