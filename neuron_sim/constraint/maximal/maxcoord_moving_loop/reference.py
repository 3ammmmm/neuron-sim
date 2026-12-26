"""Simultaneous mass-weighted recovery of point loops with prescribed supports."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal.maxcoord_moving_loop.static import BINDING as BINDING
from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class LoopResult(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    position_residual: np.ndarray
    velocity_residual: np.ndarray
    correction: np.ndarray
    impulse: np.ndarray
    support_correction: np.ndarray
    support_impulse: np.ndarray
    degenerate: np.ndarray
    position_conflict: np.ndarray
    velocity_conflict: np.ndarray


def _geometry(position, quat, linear, angular, ends, local, valid):
    nenv, nbody = position.shape[:2]
    ndynamic = linear.shape[1]
    rows = 3 * len(ends)
    arms = _math.rotate(local, quat[:, ends])
    points = position[:, ends] + arms
    gap = np.where(valid[..., None], points[:, :, 1] - points[:, :, 0], 0)
    basis = np.eye(3, dtype=position.dtype)
    jac = np.zeros((nenv, len(ends), 3, nbody, 6), dtype=position.dtype)
    for link, pair in enumerate(ends):
        for side, body in enumerate(pair):
            axes = (2 * side - 1) * basis
            jac[:, link, :, body, :3] = axes
            jac[:, link, :, body, 3:] = np.cross(arms[:, link, side, None], axes)
    jac = np.where(valid[..., None, None, None], jac, 0).reshape(nenv, rows, nbody, 6)
    world = _math.quat_to_mat(quat[:, :ndynamic]) @ angular
    weighted = jac[:, :, :ndynamic].copy()
    weighted[..., :3] *= linear[:, None, :, None]
    weighted[..., 3:] = np.einsum('erbi,ebij->erbj', weighted[..., 3:], world)
    modes, values, right = np.linalg.svd(weighted.reshape(nenv, rows, 6 * ndynamic), full_matrices=False)
    cutoff = np.finfo(position.dtype).eps * max(rows, 6 * ndynamic) * values[:, :1]
    retained = values > cutoff
    inverse = np.divide(1, values, where=retained, out=np.zeros_like(values))
    degenerate = retained.sum(axis=1) < 3 * valid.sum(axis=1)
    return gap, jac, world, modes, inverse, right, degenerate


def _components(error, modes, inverse):
    rhs = -error.reshape(len(error), -1, 1)
    coefficients = modes.swapaxes(1, 2) @ rhs
    projected = modes @ np.where(inverse[..., None] != 0, coefficients, 0)
    threshold = 16 * np.finfo(error.dtype).eps * (1 + np.linalg.norm(rhs, axis=1))
    conflict = (np.linalg.norm(rhs - projected, axis=1) > threshold)[:, 0]
    return inverse[..., None] * coefficients, conflict


def _project(weights, jac, linear, world, modes, inverse, right, valid):
    multipliers = (modes @ (inverse[..., None] * weights)).reshape(*valid.shape, 3)
    multipliers = np.where(valid[..., None], multipliers, 0)
    flat = multipliers.reshape(len(valid), -1)
    change = (right.swapaxes(1, 2) @ weights).reshape(*linear.shape, 6)
    change[..., :3] *= linear[..., None]
    change[..., 3:] = np.einsum('ebij,ebj->ebi', world, change[..., 3:])
    reaction = np.einsum('er,erbi->ebi', flat, jac[:, :, linear.shape[1]:])
    return multipliers, change, reaction


def run(xpos, xquat, velocity, omega, inv_mass, inv_inertia, support_xpos, support_xquat,
        support_velocity, support_omega, local_anchor, valid, body_id, iterations):
    """Recover one frame without integrating time. All velocities are world COM twists.

    Dynamic and prescribed states are (env, body, 3/4), unit wxyz body-to-world.
    Static body_id (link, 2) indexes dynamics followed by current-frame supports.
    SPD or zero body inverse inertia (body, 3, 3), inverse mass (body,), body-local
    anchors (link, 2, 3) and boolean valid (link,) may also carry an env axis.

    Each position round solves J M^-1 J.T in the responsive subspace and
    applies a world rotation vector. Physical velocities are projected once
    at the final pose. Residuals are end 1 minus end 0, multipliers act on
    end 1, support totals are linear then angular about each support COM.
    Position totals are pseudo-impulses, not part of the velocity impulse.
    Disabled links return zeros. Per-env flags describe the final Jacobian:
    missing active rank, and gap/speed components outside its response range
    (not ordinary finite-budget error). Redundant rows share minimum-norm load.
    """
    dtype = xpos.dtype
    fields = (xquat, velocity, omega, inv_mass, inv_inertia, support_xpos, support_xquat,
              support_velocity, support_omega, local_anchor)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    nenv, ndynamic, _ = xpos.shape
    nsupport = support_xpos.shape[1]
    for count, pos, quat, speed, spin in ((ndynamic, xpos, xquat, velocity, omega),
                                          (nsupport, support_xpos, support_xquat, support_velocity, support_omega)):
        if any(field.shape != (nenv, count, 3) for field in (pos, speed, spin)) or quat.shape != (nenv, count, 4):
            raise ValueError('expected COM vectors and wxyz quaternions')
    ends = np.asarray(body_id)
    if ends.ndim != 2 or ends.shape[1] != 2 or not np.issubdtype(ends.dtype, np.integer):
        raise ValueError('expected integer endpoint pairs')
    if np.any((ends < 0) | (ends >= ndynamic + nsupport)) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('expected distinct in-range endpoints')
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    inv_mass = np.broadcast_to(inv_mass, (nenv, ndynamic))
    inv_inertia = np.broadcast_to(inv_inertia, (nenv, ndynamic, 3, 3))
    local = np.broadcast_to(local_anchor, (nenv, len(ends), 2, 3))
    valid = np.broadcast_to(valid, (nenv, len(ends)))
    if valid.dtype != np.bool_ or np.any(inv_mass < 0):
        raise ValueError('expected boolean valid and nonnegative inverse masses')
    linear = np.sqrt(inv_mass)
    locked = ~np.any(inv_inertia, axis=(-2, -1))
    inertia = np.where(locked[..., None, None], np.eye(3, dtype=dtype), inv_inertia)
    lower, failed = _chol.factor(inertia.reshape(-1, 3, 3))
    if np.any(failed):
        raise ValueError('expected positive definite or zero inverse inertia')
    angular = np.where(locked[..., None, None], 0, lower.reshape(inv_inertia.shape))

    position = np.concatenate((xpos, support_xpos), axis=1)
    quat = np.concatenate((xquat, support_xquat), axis=1)
    spatial = np.concatenate((np.concatenate((velocity, omega), axis=-1),
                              np.concatenate((support_velocity, support_omega), axis=-1)), axis=1)
    correction = np.zeros((nenv, len(ends), 3), dtype=dtype)
    support_correction = np.zeros((nenv, nsupport, 6), dtype=dtype)
    for step in range(iterations + 1):
        gap, jac, world, modes, inverse, right, degenerate = _geometry(
            position, quat, linear, angular, ends, local, valid)
        weights, position_conflict = _components(gap, modes, inverse)
        if step == iterations:
            break
        delta, change, reaction = _project(weights, jac, linear, world, modes, inverse, right, valid)
        correction += delta
        support_correction += reaction
        position[:, :ndynamic] += change[..., :3]
        axis, angle = _math.normalize_with_norm(change[..., 3:])
        current = quat[:, :ndynamic]
        rotated = _math.normalize(_math.quat_mul(_math.axis_angle_to_quat(axis, angle), current))
        current[:] = np.where(angle[..., None] > 0, rotated, current)

    relative = np.einsum('erbi,ebi->er', jac, spatial).reshape(gap.shape)
    weights, velocity_conflict = _components(relative, modes, inverse)
    impulse, change, support_impulse = _project(weights, jac, linear, world, modes, inverse, right, valid)
    spatial[:, :ndynamic] += change
    residual = np.einsum('erbi,ebi->er', jac, spatial).reshape(gap.shape)
    return LoopResult(position[:, :ndynamic], quat[:, :ndynamic], spatial[:, :ndynamic, :3],
                      spatial[:, :ndynamic, 3:], gap, residual, correction, impulse, support_correction,
                      support_impulse, degenerate, position_conflict, velocity_conflict)
