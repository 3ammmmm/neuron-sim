"""Coupled end-state PD with a bounded integral force bias."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.implicit_pd_coupled.reference import _solve


class Result(NamedTuple):
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    saturated: np.ndarray
    next_integral: np.ndarray


def run(inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep,
        integral, ki, integral_min, integral_max, *, backcalc=0, conditional=False,
        force_min=-np.inf, force_max=np.inf, enabled=True, reset=False):
    """Advance one frame. All outputs have shape (nenv, nv); saturated is boolean.

    inertia is a float32/64 SPD batch. timestep and reset may be per environment
    (1-D); reset may also be per slot (2-D). Other inputs broadcast to (nenv, nv).
    The clipped incoming integral is a force, fixed during the coupled solve.
    Feed next_integral back as integral. Its rate is ki times actual end-position
    error plus backcalc (1/s) times submitted minus unlimited force. Conditional
    integration suppresses only error driving further into saturation.

    Disabled drives exert no force. They and zero-ki drives hold their state;
    zero ki removes the bias entirely, recovering implicit_pd_coupled.step.
    Reset takes precedence, clearing bias and history for this frame (PD remains).
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if dtype not in (np.float32, np.float64) or inertia.ndim != 3:
        raise ValueError('expected a float32 or float64 inertia batch')
    if not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError('expected symmetric inertia')
    shape = inertia.shape[:2]
    timestep = np.asarray(timestep, dtype=dtype)
    if timestep.ndim == 1:
        timestep = timestep[:, None]
    timestep = np.broadcast_to(timestep, (shape[0], 1))
    reset = np.asarray(reset)
    if reset.ndim == 1:
        reset = reset[:, None]
    enabled, reset, conditional = (np.broadcast_to(mask, shape) for mask in (enabled, reset, conditional))
    if any(mask.dtype != np.bool_ for mask in (enabled, reset, conditional)):
        raise ValueError('expected boolean masks')
    (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, integral, ki, integral_min,
     integral_max, backcalc, force_min, force_max) = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        for value in (qpos, qvel, target_qpos, target_qvel, kp, kd, qfrc_applied, integral, ki,
                      integral_min, integral_max, backcalc, force_min, force_max)
    )
    if not np.all(np.isfinite(timestep) & (timestep > 0)):
        raise ValueError('expected positive finite timestep')
    if not all(np.all(np.isfinite(gain) & (gain >= 0)) for gain in (kp, kd, ki, backcalc)):
        raise ValueError('expected finite nonnegative gains')
    if not np.all(force_min <= force_max):
        raise ValueError('expected ordered force limits')
    if not np.all(np.isfinite(integral_min) & (integral_min <= 0) & (integral_max >= 0) & np.isfinite(integral_max)):
        raise ValueError('expected finite integral limits containing zero')

    advance = enabled & (ki > 0) & ~reset
    if not np.all(np.isfinite(integral[advance])):
        raise ValueError('expected finite active integral')
    bias = np.where(advance, np.clip(integral, integral_min, integral_max), 0)
    kp = np.where(enabled, kp, 0)
    kd = np.where(enabled, kd, 0)
    feedback = kp * (target_qpos - qpos - timestep * qvel) + kd * (target_qvel - qvel) + bias
    diagonal = timestep * (kd + timestep * kp)
    effective = inertia.copy()
    axes = np.arange(shape[1])
    effective[:, axes, axes] += diagonal
    predicted = _solve(effective, feedback + qfrc_applied)
    unlimited = feedback - diagonal * predicted
    force = np.where(enabled, np.clip(unlimited, force_min, force_max), 0)
    qacc = _solve(inertia, force + qfrc_applied)

    error = target_qpos - (qpos + timestep * (qvel + timestep * qacc))
    residual = force - unlimited
    outward = ((residual < 0) & (error > 0)) | ((residual > 0) & (error < 0))
    rate = np.where(conditional & outward, 0, ki * error) + backcalc * residual
    updated = np.clip(bias + timestep * rate, integral_min, integral_max)
    history = np.where(advance, updated, np.where(reset, 0, integral))
    return Result(unlimited, force, qacc, residual != 0, history)
