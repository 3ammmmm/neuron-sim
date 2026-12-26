"""Implicit transmission feedback with primary/standby drive history."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.transmission_pd.reference import _solve


class TransferResult(NamedTuple):
    active: np.ndarray
    initial_act: np.ndarray
    act: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    delta_qvel: np.ndarray


def step(inertia, actuator_moment, actuator_length, actuator_velocity, target_length, target_velocity,
         kp, kd, timestep, *, available, derating, gain, act, active, previous_force, tau,
         act_min=-np.inf, act_max=np.inf, rate_down=np.inf, rate_up=np.inf, qfrc_applied=0):
    """Advance one frozen transmission step. Reuse active and act; pass actuator_force as previous_force.

    Inertia is SPD (nenv, nv, nv), moment J is (nenv, nu, nv). Lengths, velocities,
    PD gains and previous_force broadcast to (nenv, nu), timestep is scalar or per
    environment. Drive parameters and states broadcast to (nenv, nu, 2), primary first.
    active is the previous one-hot mask (all false for downtime or cold start).

    First available positive gain*derating wins. On a change, invert that scale on
    the last delivered load force, clipped to the new activation range. Otherwise
    keep the live activation even as its scale changes. Idle slots hold their state;
    downtime delivers zero, so recovery starts from zero, not stale activation.
    An interrupted transfer uses the most recent actual force in exactly the same way.

    Activation tracks end-state PD demand with a first-order lag (zero tau: direct).
    Zero PD gains therefore release stored activation. Solve jointly before limiting
    activation by range and slew once, then recompute motion without refitting.
    initial_act and act are drive arrays; forces are per load, last two fields per DOF.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if (dtype not in (np.float32, np.float64) or inertia.ndim != 3
            or not np.array_equal(inertia, inertia.swapaxes(1, 2))):
        raise ValueError('expected symmetric float32/64 inertia batch')
    moment = np.asarray(actuator_moment, dtype=dtype)
    if moment.ndim != 3 or moment.shape[::2] != inertia.shape[:2]:
        raise ValueError('expected (nenv, nu, nv) moment')
    loads = moment.shape[:2]
    drives = (*loads, 2)

    def batch(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    dt = np.asarray(timestep, dtype=dtype)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (loads[0], 1))
    applied = batch(qfrc_applied, inertia.shape[:2])
    length, velocity, target_length, target_velocity, kp, kd, previous_force = (
        batch(value, loads) for value in
        (actuator_length, actuator_velocity, target_length, target_velocity, kp, kd, previous_force)
    )
    gain, derating, act, tau, lower, upper, down, up = (
        batch(value, drives) for value in (gain, derating, act, tau, act_min, act_max, rate_down, rate_up)
    )
    available, active = (np.broadcast_to(value, drives) for value in (available, active))
    if available.dtype != bool or active.dtype != bool or np.any(active.sum(axis=-1) > 1):
        raise ValueError('expected boolean availability and at most one previous active drive')
    if not all(np.isfinite(value).all() for value in (dt, kp, kd, gain, derating, act, tau, previous_force)):
        raise ValueError('expected finite feedback parameters and history')
    if np.any(dt <= 0) or any(np.any(value < 0) for value in (kp, kd, gain, derating, tau)) or np.any(derating > 1):
        raise ValueError('expected positive timestep, nonnegative gains and tau, derating in [0, 1]')
    if not (np.all(lower <= 0) and np.all(upper >= 0) and np.all(down >= 0) and np.all(up >= 0)):
        raise ValueError('activation range must include zero and rates must be nonnegative')

    scale = gain * derating
    selected = available & (scale > 0)
    selected[..., 1] &= ~selected[..., 0]
    switching = selected & ~active
    seed = np.divide(previous_force[..., None], scale, out=np.zeros_like(act), where=switching)
    start = np.where(selected, np.clip(np.where(switching, seed, act), lower, upper), act)
    fraction = -np.expm1(-dt[..., None] / np.where(tau > 0, tau, 1))
    fraction = np.where(tau > 0, fraction, 1)
    retained = (1 - fraction) * start
    live_scale = np.where(selected, scale, 0)
    response = (live_scale * fraction).sum(axis=-1)
    demand = kp * (target_length - length - dt * velocity) + kd * (target_velocity - velocity)
    slope = kd + dt * kp
    free_force = (live_scale * retained).sum(axis=-1) + response * demand
    transpose = moment.swapaxes(1, 2)
    effective = inertia + transpose @ ((dt * response * slope)[..., None] * moment)
    free_load = (transpose @ free_force[..., None])[..., 0] + applied
    implicit_delta = _solve(effective, dt * free_load)
    feedback = demand - slope * (moment @ implicit_delta[..., None])[..., 0]
    raw = retained + fraction * feedback[..., None]
    unlimited_force = (live_scale * raw).sum(axis=-1)
    reachable_min = np.maximum(lower, start - dt[..., None] * down)
    reachable_max = np.minimum(upper, start + dt[..., None] * up)
    next_act = np.where(selected, np.clip(raw, reachable_min, reachable_max), act)
    force = (live_scale * next_act).sum(axis=-1)
    load = (transpose @ force[..., None])[..., 0]
    delta = _solve(inertia, dt * (load + applied))
    return TransferResult(selected, start, next_act, unlimited_force, force, load, delta)
