"""Batched XPBD tracking of moving kinematic frames."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class GoalMotion(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    target: np.ndarray
    multiplier: np.ndarray
    reaction_force: np.ndarray
    reaction_torque: np.ndarray


def _pose(pose, used):
    active = pose[used]
    length = np.hypot.reduce(active[:, 3:], axis=-1)
    if not np.isfinite(active).all() or not np.isfinite(length).all() or np.any(length == 0):
        raise ValueError('used poses require finite coordinates and nonzero quaternions')
    clean = np.zeros_like(pose)
    clean[..., 3] = 1
    active[:, 3:] /= length[:, None]
    clean[used] = active
    return clean[..., :3], clean[..., 3:]


def pbd_goal_motion(timestep, position, velocity, acceleration, inv_mass, reference, bindings,
                    previous_pose, current_pose, weights, compliance, valid, constraint_valid,
                    iterations, substeps) -> GoalMotion:
    """Track local (E,C,3) offsets with shared (C,2) particle/frame indices.

    Poses (E,G,7) are xyz,wxyz. Sample translation and shortest-arc rotation
    at each substep end. Weights (E,S,C) in [0,1] scale stiffness; zero
    releases a binding. Compliance (E,C,3) is per world axis. Apply rows
    immediately in order, restarting multipliers only between substeps.
    Return last-substep fields, with zero targets for disabled rows and
    world-space reaction forces and moments about each frame origin.
    """
    for count, minimum in ((iterations, 0), (substeps, 1)):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < minimum:
            raise ValueError('expected nonnegative integer iterations and positive integer substeps')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    step = dt / dtype.type(substeps)
    if (position.ndim != 3 or position.shape[-1] != 3 or valid.shape != position.shape[:2]
            or inv_mass.shape != valid.shape):
        raise ValueError('expected (E,P,3) positions and (E,P) mass and validity')
    if bindings.ndim != 2 or bindings.shape[1] != 2 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer particle/frame pairs')
    if previous_pose.shape != current_pose.shape or current_pose.ndim != 3 or current_pose.shape[2] != 7:
        raise ValueError('expected matching (E,G,7) poses')
    envs, frames = current_pose.shape[:2]
    nodes, goals = bindings.T
    if envs != len(position) or np.any(bindings < 0) or np.any(nodes >= position.shape[1]) or np.any(goals >= frames):
        raise ValueError('inconsistent environment count or binding index out of range')
    shape = (envs, len(bindings))
    if reference.shape != shape + (3,) or compliance.shape != reference.shape:
        raise ValueError('expected (E,C,3) references and compliance')
    if constraint_valid.shape != shape or weights.shape != (envs, substeps, len(bindings)):
        raise ValueError('expected (E,C) validity and (E,S,C) weights')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean validity masks')
    if dtype not in (np.float32, np.float64) or any(
            array.dtype != dtype for array in (previous_pose, current_pose, weights, reference, compliance)):
        raise TypeError('goal data must match particle precision')
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    enabled = constraint_valid & valid[:, nodes]
    if np.any(enabled[:, None] & ~((weights >= 0) & (weights <= 1))):
        raise ValueError('expected weights in [0,1]')
    active = enabled[:, None] & (weights > 0)
    used = active.any(axis=1)
    softness = compliance[used]
    if not np.isfinite(reference[used]).all() or not np.all(np.isfinite(softness) & (softness >= 0)):
        raise ValueError('expected finite references and finite nonnegative compliance')
    frame_used = np.zeros((envs, frames), dtype=bool)
    np.logical_or.at(frame_used, (slice(None), goals), used)
    start, first = _pose(previous_pose, frame_used)
    end, last = _pose(current_pose, frame_used)
    last = np.where(np.sum(first * last, axis=-1, keepdims=True) < 0, -last, last)
    axis, angle = _math.quat_to_axis_angle(_math.quat_mul(_math.quat_inv(first), last))
    unit_mass = np.where(inv_mass > 0, 1, inv_mass)
    for index in range(substeps):
        fraction = dtype.type((index + 1) / substeps)
        origin = (1 - fraction) * start + fraction * end
        rotation = last if index + 1 == substeps else _math.quat_mul(
            first, _math.axis_angle_to_quat(axis, fraction * angle))
        mask = active[:, index]
        arm = _math.rotate(np.where(mask[..., None], reference, 0), rotation[:, goals])
        target = np.where(mask[..., None], origin[:, goals] + arm, 0)
        prediction = pbd_predict(step, position, velocity, unit_mass, acceleration, (0, 0, 0), valid)
        projected = prediction.predicted_position.copy()
        multiplier = np.zeros_like(reference)
        solve = mask & prediction.dynamic[:, nodes]
        alpha = np.zeros_like(compliance)
        alpha[solve] = compliance[solve] / (step * step * weights[:, index][solve, None])
        for _ in range(iterations):
            for row, node in enumerate(nodes):
                env = np.flatnonzero(solve[:, row])
                mass_inv = inv_mass[env, node, None]
                scaled = alpha[env, row]
                error = projected[env, node] - target[env, row]
                change = -(error + scaled * multiplier[env, row]) / (mass_inv + scaled)
                multiplier[env, row] += change
                projected[env, node] += mass_inv * change
        velocity = pbd_velocity_recovery(step, position, projected, inv_mass, valid)
        position = projected

    force = np.zeros_like(end)
    torque = np.zeros_like(end)
    reaction = -multiplier / (step * step)
    np.add.at(force, (slice(None), goals), reaction)
    np.add.at(torque, (slice(None), goals), np.cross(arm, reaction))
    return GoalMotion(prediction.predicted_position, position, velocity, target, multiplier, force, torque)
