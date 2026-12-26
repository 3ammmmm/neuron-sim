"""Substepped torque friction for persistent rigid contacts."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.pgs.pgs_angular_friction.reference import pgs_angular_friction


class RotationalTrace(NamedTuple):
    relative: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    delta: np.ndarray
    angular: np.ndarray
    xquat: np.ndarray


def advance(xquat, angular, inv_inertia, body, frame, normal_impulse, friction, valid,
            timestep, iterations=1) -> RotationalTrace:
    """Advance world angular velocities and wxyz attitudes over one timestep.

    Body fields start with (env, body); inverse inertia is body-local. Zero
    inertia response preserves prescribed spin. Each valid (env, slot) names
    two distinct bodies. Frame rows (normal, two tangents) are given in world
    coordinates per (env, slot, substep), as is the scalar normal impulse.
    Nonnegative friction broadcasts to (env, slot, 3), twist then two rolls.

    Contact traces give entry relative speed (1 minus 0), diagonal response,
    cumulative impulse on side 1 and its net change in the current frame.
    History starts at zero and is already in the velocities thereafter.
    Body traces are post-step. All traces use axis 2 for substeps.
    """
    steps = normal_impulse.shape[2]
    if not steps or isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError('expected positive substep and sweep counts')
    dtype = angular.dtype
    if dtype not in (np.float32, np.float64) or any(
        field.dtype != dtype for field in (xquat, inv_inertia, frame, normal_impulse)
    ):
        raise ValueError('expected matching float32 or float64 arrays')
    duration = np.asarray(timestep, dtype=dtype) / dtype.type(steps)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a positive finite timestep')
    if valid.dtype != np.bool_ or body.dtype.kind not in 'iu':
        raise ValueError('expected boolean validity and integer body ids')
    ids = body[valid]
    if np.any((ids < 0) | (ids >= angular.shape[1])) or np.any(ids[:, 0] == ids[:, 1]):
        raise ValueError('expected distinct in-range body ids')

    env = np.arange(len(angular))[:, None]
    first, second = np.moveaxis(np.where(valid[..., None], body, 0), -1, 0)
    friction = np.broadcast_to(np.asarray(friction, dtype=dtype), (*valid.shape, 3))
    cvel = np.zeros((*angular.shape[:2], 6), dtype)
    cvel[..., :3] = angular
    world_impulse = np.zeros((*valid.shape, 3), dtype)
    trace = []
    for step in range(steps):
        axes = np.where(valid[..., None, None], frame[:, :, step], 0)
        rotation = _math.quat_to_mat(xquat)
        inertia = rotation @ inv_inertia @ rotation.swapaxes(-1, -2)
        combined = inertia[env, first] + inertia[env, second]
        response = np.sum((axes @ combined) * axes, axis=-1)
        spin = cvel[env, second, :3] - cvel[env, first, :3]
        relative = np.einsum('ecij,ecj->eci', axes, spin)
        history = np.einsum('ecij,ecj->eci', axes, world_impulse)
        impulse, delta, cvel = pgs_angular_friction(
            cvel, inertia, body, axes, normal_impulse[:, :, step], friction, history, valid, iterations
        )
        world_impulse = np.einsum('ecij,eci->ecj', axes, impulse)
        angular = cvel[..., :3]
        axis, speed = _math.normalize_with_norm(angular)
        increment = _math.axis_angle_to_quat(axis, speed * duration)
        rotated = _math.normalize(_math.quat_mul(increment, xquat))
        xquat = np.where(speed[..., None] > 0, rotated, xquat)
        trace.append((relative, response, impulse, delta, angular, xquat))
    return RotationalTrace(*(np.stack(field, axis=2) for field in zip(*trace, strict=True)))
