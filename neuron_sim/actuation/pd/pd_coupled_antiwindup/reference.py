"""Joint implicit feedback and transmission-space integral recovery."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled.reference import _solve
from neuron_sim.actuation.pd.pd_actuator_allocation.reference import _allocate, _mv


class Result(NamedTuple):
    target: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    unmet: np.ndarray
    qacc: np.ndarray
    delta_qvel: np.ndarray
    next_integral: np.ndarray


def step(inertia, actuator_moment, qpos, qvel, target_qpos, target_qvel, kp, kd, timestep,
         integral, ki, backcalc, *, force_min=-np.inf, force_max=np.inf, available=True,
         reset=False, weight=1, qfrc_applied=0):
    """Advance one frame with SPD inertia (nenv,nv,nv) and frozen J (nenv,nu,nv).

    State, targets, PD gains and external force broadcast to (nenv,nv).
    Integral history (force units), ki, limits, availability and positive
    allocation weights broadcast to (nenv,nu). Timestep and backcalc (1/s)
    are scalar or per environment. Reset is per environment or (nenv,nu).

    A is J.T restricted to available, non-reset channels with positive ki.
    Hold A @ integral fixed during implicit feedback. Allocate the target
    as in pd_actuator_allocation, then use actual end-position error e.
    The minimum-norm rate solves A @ rate ~= A @ (ki * A.T @ e) - backcalc
    * unmet. Thus neither unreachable loads nor redundant null modes wind up.
    Feed next_integral back as integral. Disabled integrators hold history;
    reset clears it immediately without disabling allocation or PD.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if dtype not in (np.float32, np.float64) or inertia.ndim != 3:
        raise ValueError('Expected float32 or float64 inertia batch')
    if not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError('Expected symmetric inertia')
    moment = np.asarray(actuator_moment, dtype=dtype)
    if moment.ndim != 3 or moment.shape[::2] != inertia.shape[:2]:
        raise ValueError('Expected actuator_moment of shape (nenv, nu, nv)')
    nenv, nu, nv = moment.shape

    def column(value):
        value = np.asarray(value)
        return value[:, None] if value.ndim == 1 else value

    timestep, backcalc = (np.broadcast_to(column(value).astype(dtype), (nenv, 1))
                          for value in (timestep, backcalc))
    if not np.all(np.isfinite(timestep) & (timestep > 0)):
        raise ValueError('Expected positive finite timestep')
    qpos, qvel, target_qpos, target_qvel, kp, kd, applied = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, nv))
        for value in (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied))
    available = np.broadcast_to(np.asarray(available, bool), (nenv, nu))
    reset = np.broadcast_to(column(reset).astype(bool), (nenv, nu))
    moment = np.where(available[..., None], moment, 0)
    weight, lower, upper, ki = (
        np.where(available, np.asarray(value, dtype=dtype), fallback)
        for value, fallback in ((weight, 1), (force_min, 0), (force_max, 0), (ki, 0)))
    if not np.all(np.isfinite(weight) & (weight > 0)):
        raise ValueError('Expected positive finite weights')
    if not np.all((lower <= upper) & (lower < np.inf) & (upper > -np.inf)):
        raise ValueError('Expected ordered force limits with a finite feasible point')
    if not all(np.all(np.isfinite(gain) & (gain >= 0)) for gain in (kp, kd, ki, backcalc)):
        raise ValueError('Expected finite nonnegative gains')

    history = np.where(reset, 0, np.asarray(integral, dtype=dtype))
    active = (ki > 0) & ~reset & np.any(moment != 0, axis=2)
    if not np.all(np.isfinite(history[active])):
        raise ValueError('Expected finite active integral')
    arms = np.where(active[..., None], moment, 0)
    action = arms.swapaxes(1, 2)
    bias = _mv(action, np.where(active, history, 0))
    feedback = kp * (target_qpos - qpos - timestep * qvel) + kd * (target_qvel - qvel) + bias
    diagonal = timestep * (kd + timestep * kp)
    effective = inertia.copy()
    axes = np.arange(nv)
    effective[:, axes, axes] += diagonal
    target = feedback - diagonal * _solve(effective, feedback + applied)
    force = _allocate(moment, target, weight, lower, upper)
    actual = _mv(moment.swapaxes(1, 2), force)
    unmet = target - actual
    qacc = _solve(inertia, actual + applied)
    delta = timestep * qacc
    error = target_qpos - (qpos + timestep * (qvel + delta))
    reachable = np.any(_mv(arms, unmet) != 0, axis=1, keepdims=True)
    desired_rate = _mv(action, ki * _mv(arms, error)) - backcalc * np.where(reachable, unmet, 0)
    inverse = np.linalg.pinv(action, rcond=np.finfo(dtype).eps * max(nu, nv))
    updated = np.where(active, history + timestep * _mv(inverse, desired_rate), history)
    return Result(target, force, actual, unmet, qacc, delta, updated)
