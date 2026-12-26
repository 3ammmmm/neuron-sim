"""Batched hierarchical implicit PD with persistent joint force stops."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class PriorityResult(NamedTuple):
    velocity: np.ndarray
    unmet: np.ndarray
    layer_force: np.ndarray
    layer_active: np.ndarray
    qfrc_actuator: np.ndarray
    qvel: np.ndarray
    active: np.ndarray


def _mv(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _directions(protected, active):
    """Orthonormal force directions preserving all earlier task velocities."""
    nv = active.shape[1]
    stops = np.eye(nv, dtype=protected.dtype) * active[..., None]
    rows = np.concatenate((protected, stops), axis=1)
    norm = np.linalg.norm(rows, axis=2, keepdims=True)
    rows = rows / np.where(norm > 0, norm, 1)
    _, singular, right = np.linalg.svd(rows, full_matrices=False)
    cutoff = np.finfo(rows.dtype).eps * rows.shape[1] * singular[:, :1]
    free = singular <= cutoff
    basis = np.where(free[..., None] & ~active[:, None, :], right, 0)
    return basis, free


def _layer(response, motion, protected, drive, weight, force, active, lower, upper):
    """Minimize incremental kinetic cost plus implicit feedback on each free face.

    For force increment p since entering the layer and A = J R, solve
    Z.T [R p - A.T (drive - weight * A p)] = 0 in feasible directions Z.
    Walk to the first stop and refit there, keeping the original cost origin.
    """
    nv = force.shape[1]
    identity = np.eye(nv, dtype=force.dtype)
    start = force
    done = np.zeros_like(force[:, :1], dtype=bool)
    for _ in range(nv + 1):
        basis, free = _directions(protected, active)
        transpose = basis.swapaxes(1, 2)
        reduced = motion @ transpose
        cutoff = np.finfo(force.dtype).eps * (motion.shape[1] + nv) * np.linalg.norm(motion, axis=2)
        reduced = np.where((np.linalg.norm(reduced, axis=2) > cutoff)[..., None], reduced, 0)
        offset = force - start
        residual = drive - weight * _mv(motion, offset)
        rhs = _mv(reduced.swapaxes(1, 2), residual) - _mv(basis, _mv(response, offset))
        system = basis @ response @ transpose + identity * (~free)[..., None]
        system += reduced.swapaxes(1, 2) @ (weight[..., None] * reduced)
        factor, failed = _chol.factor(system)
        if failed.any():
            raise ValueError("Nonpositive reduced inertia")
        delta = _mv(transpose, _chol.solve(factor, rhs))
        trial = force + delta
        clipped = np.clip(trial, lower, upper)
        outside = trial != clipped
        fraction = np.full_like(force, np.inf)
        np.divide(clipped - force, delta, out=fraction, where=outside)
        first = fraction.min(axis=1, keepdims=True)
        hit = outside & (fraction == first)
        moved = np.clip(force + np.minimum(first, 1) * delta, lower, upper)
        force = np.where(done, force, np.where(hit, clipped, moved))
        active = active | hit | ((force != start) & ((force == lower) | (force == upper)))
        done |= ~outside.any(axis=1, keepdims=True)
    return force, active


def step(mass_response, jac, priority, xpos, qvel, target_xpos, target_vel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, weight=1) -> PriorityResult:
    """Advance one frozen-J step. Smaller integer priorities run first.

    SPD inverse mass R (nenv, nv, nv) sets precision; jac is (nenv, ntask, nv).
    Row inputs broadcast to (nenv, ntask), joint inputs to (nenv, nv), timestep
    to (nenv,). Force intervals contain zero. A zero-width interval locks a
    motor, not its joint velocity. Stops reached by a layer stay locked.

    Equal priorities solve together with weight multiplying both gains. Each
    subsequent increment preserves the achieved J R force of all driven rows.
    With no direction, submit no increment. layer_force and layer_active are
    cumulative snapshots (nenv, ntask, nv) indexed by original task row.
    velocity is final J qvel; unmet is desired minus actual velocity, where
    desired = (kp * position_error + kd * target_vel) / (kd + timestep * kp).
    Disabled or zero-gain/weight rows have zero demand residual and impose no
    constraint. qfrc_actuator, qvel and active are final joint quantities.
    """
    response = np.asarray(mass_response)
    dtype = response.dtype
    if dtype not in (np.float32, np.float64) or response.ndim != 3 or not response.shape[1]:
        raise ValueError("Expected float32/64 inverse mass batch")
    if not np.isfinite(response).all() or not np.array_equal(response, response.swapaxes(1, 2)):
        raise ValueError("Expected finite symmetric inverse mass")
    if _chol.factor(response)[1].any():
        raise ValueError("Expected positive definite inverse mass")
    nenv, nv = response.shape[:2]
    jac = np.asarray(jac, dtype=dtype)
    if jac.ndim != 3 or jac.shape[::2] != (nenv, nv):
        raise ValueError("Expected jac (nenv, ntask, nv)")
    priority = np.broadcast_to(priority, jac.shape[:2])
    enabled = np.broadcast_to(enabled, priority.shape)
    if priority.dtype.kind not in 'iu' or not np.isin(enabled, [0, 1]).all():
        raise ValueError("Expected integer priorities and binary enabled mask")
    xpos, target_xpos, target_vel, kp, kd, weight = (
        np.broadcast_to(np.asarray(value, dtype=dtype), priority.shape)
        for value in (xpos, target_xpos, target_vel, kp, kd, weight)
    )
    qvel, lower, upper = (np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, nv))
                          for value in (qvel, force_min, force_max))
    dt = np.broadcast_to(np.asarray(timestep, dtype=dtype), (nenv,))[:, None]
    if not all(np.isfinite(value).all() for value in (jac, xpos, qvel, target_xpos, target_vel, kp, kd, weight, dt)):
        raise ValueError("Expected finite inputs")
    if np.any(dt <= 0) or any(np.any(value < 0) for value in (kp, kd, weight)):
        raise ValueError("Expected positive timestep and nonnegative gains and weights")
    if not np.all((lower <= 0) & (upper >= 0)):
        raise ValueError("Force limits must contain zero")

    gain = kd + dt * kp
    target = kp * (target_xpos - xpos) + kd * target_vel
    driven = (enabled != 0) & (weight > 0) & (gain > 0)
    motion = jac @ response
    force = np.zeros_like(qvel)
    active = lower == upper
    layer_force = np.zeros_like(jac)
    layer_active = np.zeros_like(jac, dtype=bool)
    end = qvel
    ordered = np.sort(priority, axis=1)
    for index in range(priority.shape[1]):
        level = ordered[:, index:index + 1]
        rows = priority == level
        if index:
            rows &= level != ordered[:, index - 1:index]
        scale = np.where(rows & driven, weight, 0)
        protected = np.where(((priority < level) & driven)[..., None], motion, 0)
        drive = scale * (target - gain * _mv(jac, end))
        force, active = _layer(response, motion, protected, drive, dt * scale * gain, force, active, lower, upper)
        end = qvel + dt * _mv(response, force)
        layer_force = np.where(rows[..., None], force[:, None, :], layer_force)
        layer_active = np.where(rows[..., None], active[:, None, :], layer_active)
    velocity = _mv(jac, end)
    desired = np.divide(target, gain, out=np.zeros_like(target), where=driven)
    return PriorityResult(velocity, np.where(driven, desired - velocity, 0), layer_force, layer_active,
                          force, end, active)
