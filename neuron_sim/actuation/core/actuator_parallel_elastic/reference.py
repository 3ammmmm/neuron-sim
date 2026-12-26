"""Implicit load step for torque drives in parallel with unilateral springs."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class ParallelElasticResult(NamedTuple):
    qvel: np.ndarray
    actuator_length: np.ndarray
    actuator_velocity: np.ndarray
    active_force: np.ndarray
    spring_force: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    elastic_energy: np.ndarray
    active_power: np.ndarray
    spring_power: np.ndarray
    drive_work: np.ndarray
    regen_work: np.ndarray
    load_work: np.ndarray


def _mv(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _response(inertia, moment, qvel, applied, stretch, stiffness, dt):
    """Active set for nonnegative tension; keep a feasible tension between solves."""
    transpose = moment.swapaxes(1, 2)
    free_stretch = stretch + dt * _mv(moment, qvel)
    taut = np.zeros_like(stretch, dtype=bool)
    tension = np.zeros_like(stretch)
    for _ in range(2 * (moment.shape[1] + 1) ** 2):
        gain = np.where(taut, stiffness, 0)
        effective = inertia + transpose @ ((dt * dt * gain)[..., None] * moment)
        lower, failed = _chol.factor(effective)
        if np.any(failed):
            raise ValueError('expected positive definite inertia')
        impulse = dt * (applied - _mv(transpose, gain * free_stretch))
        velocity = qvel + _chol.solve(lower, impulse)
        speed = _mv(moment, velocity)
        end_stretch = stretch + dt * speed
        trial = stiffness * end_stretch
        blocked = taut & (trial < 0)
        enter = ~taut & (trial > 0)
        if not np.any(blocked | enter):
            return velocity, speed, np.maximum(end_stretch, 0)

        fraction = np.full_like(tension, np.inf)
        np.divide(tension, tension - trial, out=fraction, where=blocked)
        alpha = fraction.min(axis=1, keepdims=True)
        leaving = blocked & (fraction == alpha)
        largest = trial.max(axis=1, where=enter, initial=0, keepdims=True)
        entering = enter & (trial == largest) & np.isinf(alpha)
        tension = np.maximum(tension + np.minimum(alpha, 1) * (trial - tension), 0)
        tension = np.where(taut & ~leaving, tension, 0)
        taut = (taut & ~leaving) | entering
    raise RuntimeError('parallel spring active set did not converge')


def step(inertia, actuator_moment, qvel, actuator_length, ctrl, stiffness, timestep, *,
         rest_length=0, preload=0, force_min=-np.inf, force_max=np.inf, enabled=True,
         qfrc_applied=0) -> ParallelElasticResult:
    """Advance an SPD load (nenv,nv,nv) with fixed signed moments (nenv,nu,nv).

    qvel is (nenv,nv); external forces broadcast to that shape. Channel inputs
    broadcast to (nenv,nu), timestep is scalar or per environment. ctrl is a
    force request, limited before assembly. Disabling it leaves springs intact.
    Preload is an extension offset, not part of the carried actuator_length.
    Spring tension is k * max(end_length - rest_length + preload, 0).
    Powers use end velocity, positive into the load. Per environment, drive_work
    and regen_work are nonnegative active work in each direction. load_work
    includes signed active and spring work once each, excluding external work.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if dtype not in (np.float32, np.float64) or inertia.ndim != 3:
        raise ValueError('expected float32 or float64 inertia batch')
    if not np.array_equal(inertia, inertia.swapaxes(1, 2)) or not np.isfinite(inertia).all():
        raise ValueError('expected finite symmetric inertia')
    moment = np.asarray(actuator_moment, dtype=dtype)
    qvel = np.asarray(qvel, dtype=dtype)
    if moment.ndim != 3 or moment.shape[::2] != inertia.shape[:2] or qvel.shape != inertia.shape[:2]:
        raise ValueError('inconsistent load and transmission shapes')
    shape = moment.shape[:2]
    dt = np.asarray(timestep, dtype=dtype)
    dt = np.broadcast_to(dt[:, None] if dt.ndim == 1 else dt, (shape[0], 1))
    external = np.broadcast_to(np.asarray(qfrc_applied, dtype=dtype), qvel.shape)
    length, ctrl, stiffness, rest, preload, lower, upper = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        for value in (actuator_length, ctrl, stiffness, rest_length, preload, force_min, force_max)
    )
    enabled = np.broadcast_to(enabled, shape)
    if enabled.dtype != np.bool_ or not np.all((lower <= upper) & (lower < np.inf) & (upper > -np.inf)):
        raise ValueError('expected boolean enabled and ordered force limits')
    fields = moment, qvel, dt, external, length, ctrl, stiffness, rest, preload
    if not all(np.isfinite(value).all() for value in fields):
        raise ValueError('expected finite states and parameters')
    if np.any(stiffness < 0) or np.any(dt < 0):
        raise ValueError('expected nonnegative stiffness and timestep')

    active = np.where(enabled, np.clip(ctrl, lower, upper), 0)
    transpose = moment.swapaxes(1, 2)
    applied = external + _mv(transpose, active)
    velocity, speed, extension = _response(inertia, moment, qvel, applied, length - rest + preload, stiffness, dt)
    spring = -stiffness * extension
    force = active + spring
    active_power = active * speed
    spring_power = spring * speed
    duration = dt[:, 0]
    drive = duration * np.maximum(active_power, 0).sum(axis=1)
    regen = duration * np.maximum(-active_power, 0).sum(axis=1)
    work = duration * (active_power + spring_power).sum(axis=1)
    return ParallelElasticResult(velocity, length + dt * speed, speed, active, spring, force,
                                 _mv(transpose, force), -0.5 * spring * extension, active_power, spring_power,
                                 drive, regen, work)
