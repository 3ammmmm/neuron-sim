"""Bounded allocation of an implicit generalized PD command."""

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.actuation.pd.implicit_pd_coupled import reference as implicit_pd_coupled


def _mv(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _allocate(moment, target, weight, lower, upper):
    """Walk feasible faces, blocking the first hit or releasing a wrong-sign bound."""
    nenv, nu, nv = moment.shape
    if not nu:
        return lower.copy()
    axes = np.arange(nu)
    scale = 1 / np.sqrt(weight)
    force = np.clip(np.zeros_like(weight), lower, upper)
    locked = lower == upper
    active = locked.copy()
    eps = np.finfo(moment.dtype).eps * max(nu, nv)
    for _ in range(4 * nu + 1):
        fixed = np.where(active, force, 0)
        remainder = target - _mv(moment.swapaxes(1, 2), fixed)
        free_scale = np.where(active, 0, scale)
        design = moment.swapaxes(1, 2) * free_scale[:, None, :]
        inverse = np.linalg.pinv(design, rcond=eps)
        scaled = _mv(inverse, remainder)
        trial = fixed + free_scale * scaled

        clipped = np.clip(trial, lower, upper)
        outside = np.abs(trial - clipped) > eps * (1 + np.abs(clipped))
        fraction = np.full((nenv, nu), np.inf, dtype=moment.dtype)
        np.divide(clipped - force, trial - force, out=fraction, where=outside)
        hit = outside.any(axis=1, keepdims=True)
        block = hit & (axes == fraction.argmin(axis=1, keepdims=True))
        step = np.minimum(1, fraction.min(axis=1, keepdims=True))
        moved = np.clip(force + step * (trial - force), lower, upper)
        force = np.where(hit & ~block, moved, clipped)

        residual = remainder - _mv(design, scaled)
        sign = np.where(force == lower, 1, -1).astype(moment.dtype)
        gain = sign * _mv(moment, residual)
        noise = eps * (1 + _mv(abs(moment), abs(remainder) + _mv(abs(design), abs(scaled))))
        dual = _mv(inverse.swapaxes(1, 2), scaled)
        saving = sign * (_mv(moment, dual) - weight * force)
        releasable = active & ~locked & ~hit
        improve = releasable & (gain > noise)
        cheaper = releasable & (abs(gain) <= noise) & (saving > eps * (1 + abs(weight * force)))
        score = np.where(improve.any(axis=1, keepdims=True),
                         np.where(improve, gain, 0), np.where(cheaper, saving, 0))
        release = (score > 0) & (axes == score.argmax(axis=1, keepdims=True))
        active = (active | block) & ~release
    return force


def step(inertia, actuator_moment, qpos, qvel, target_qpos, target_qvel, kp, kd, timestep,
         available=True, weight=1, force_min=-np.inf, force_max=np.inf, qfrc_applied=0):
    """Return target, actuator_force, qfrc_actuator, unmet force and delta_qvel.

    Use coupled PD's state and SPD inertia conventions. J = actuator_moment
    has shape (nenv, nu, nv), frozen for this step. Availability, positive
    effort weights and force limits broadcast to (nenv, nu). Only the second
    output is actuator-sized; all others have shape (nenv, nv).

    Minimize ||J.T f - target||, breaking ties by sum(weight * f**2).
    Each free solve uses the weighted minimum-norm least-squares solution,
    projecting away unreachable directions at deficient rank. Return the
    feasible iterate after 4*nu+1 rounds. Unavailable channels are fixed at
    zero regardless of limits; with none available only external load acts.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    timestep = np.asarray(timestep, dtype=dtype)
    if timestep.ndim == 1:
        timestep = timestep[:, None]
    applied = np.asarray(qfrc_applied, dtype=dtype)
    target, _, _ = implicit_pd_coupled.step(
        inertia, qpos, qvel, target_qpos, target_qvel, kp, kd, applied, timestep)
    moment = np.asarray(actuator_moment, dtype=dtype)
    if moment.ndim != 3 or moment.shape[::2] != target.shape:
        raise ValueError("Expected actuator_moment of shape (nenv, nu, nv)")
    available = np.broadcast_to(np.asarray(available, dtype=bool), moment.shape[:2])
    moment = np.where(available[..., None], moment, 0)
    weight, lower, upper = (
        np.where(available, np.broadcast_to(np.asarray(value, dtype=dtype), available.shape), fallback)
        for value, fallback in ((weight, 1), (force_min, 0), (force_max, 0))
    )
    if not np.all(np.isfinite(weight) & (weight > 0)):
        raise ValueError("Expected positive finite weights")
    if not np.all((lower <= upper) & (lower < np.inf) & (upper > -np.inf)):
        raise ValueError("Expected ordered force limits with a finite feasible point")
    force = _allocate(moment, target, weight, lower, upper)
    actual = _mv(moment.swapaxes(1, 2), force)
    factor, _ = _chol.factor(inertia)
    delta_qvel = _chol.solve(factor, timestep * (actual + applied))
    return target, force, actual, target - actual, delta_qvel
