"""Reconstruct sleeping bodies in a prescribed moving frame before solving."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit

RELATIVE = 1
ACCELERATION = 2
SWITCH = 4
MISSING = 8
CONFLICT = 16
EXTERNAL = 32
MIXED = 64


class MovingFrame(NamedTuple):
    state: sleep_commit.SleepState
    activity: np.ndarray
    acceleration: np.ndarray
    reason: np.ndarray
    wake: np.ndarray
    first_awake: np.ndarray


def run(state, members, selected, previous_support, support, xpos, xquat, previous_qvel,
        local_pos, local_quat, local_qvel, xfrc_applied, dt, *, linear_limit, angular_limit,
        acceleration_limit, angular_acceleration_limit) -> MovingFrame:
    """Prepare current world COM state, without integrating or applying the wrench.

    members (env, island, body) is the current disjoint partition; selected
    and reason are per island. Support IDs are per body, stable across frames.
    Support poses (env, support, previous/current, xyz or unit wxyz) and the
    preceding interval's world origin twist previous_qvel (env, support, 6)
    define constant-step differences. Rotations take the shortest arc.

    Local COM pose and relative twist are current, expressed in support axes.
    activity and acceleration are per-body pairs of linear/angular norms.
    Limits are scalar or per environment. Any nonzero world force or torque
    requests wake; apply it only in the subsequent dynamic step.

    A changed, out-of-range or inconsistent sleeping reference wakes the
    island using its cached inertial state, never reinterpreting local data.
    Only sleepers in selected islands are reconstructed. Active peers keep
    their world state; a mixed merge wakes all and invalidates solver seeds.
    """
    shape = state.sleeping.shape
    if (members.ndim != 3 or members.shape[::2] != shape or selected.shape != members.shape[:2]
            or any(mask.dtype != np.bool_ for mask in (members, selected, state.sleeping))
            or np.any(members.sum(axis=1) > 1)):
        raise ValueError('expected disjoint boolean islands and matching masks')
    if any(ids.shape != shape or ids.dtype.kind != 'i' for ids in (support, previous_support)):
        raise ValueError('expected signed integer support IDs per body')
    dtype = state.xpos.dtype
    frames = (shape[0], xpos.shape[1])
    fields = ((state.xpos, 3), (state.xquat, 4), (state.qvel, 6), (state.qacc_warmstart, 6),
              (local_pos, 3), (local_quat, 4), (local_qvel, 6), (xfrc_applied, 6))
    if (dtype not in (np.float32, np.float64)
            or any(field.dtype != dtype or field.shape != shape + (width,) for field, width in fields)
            or any(field.dtype != dtype or field.shape != frames + tail for field, tail in
                   ((xpos, (2, 3)), (xquat, (2, 4)), (previous_qvel, (6,))))):
        raise ValueError('expected matching float32 or float64 state and support arrays')
    step, linear, angular, accel, spin = params = tuple(
        np.broadcast_to(np.asarray(value, dtype=dtype), shape[:1])
        for value in (dt, linear_limit, angular_limit, acceleration_limit, angular_acceleration_limit))
    if np.any(step <= 0) or any(np.any(~np.isfinite(value) | (value < 0)) for value in params):
        raise ValueError('expected positive finite dt and finite nonnegative limits')

    chosen = members & selected[..., None]
    frozen = chosen & state.sleeping[:, None, :]
    reason = np.zeros(selected.shape, np.uint8)
    missing = (support < 0) | (support >= frames[1])
    reason[(frozen & missing[:, None, :]).any(axis=2)] |= MISSING
    changed = ~missing & (support != previous_support)
    reason[(frozen & changed[:, None, :]).any(axis=2)] |= SWITCH
    env, island, body = np.nonzero(frozen & ~missing[:, None, :])
    ids = support[env, body]
    minimum = np.full(selected.shape, np.iinfo(support.dtype).max, support.dtype)
    np.minimum.at(minimum, (env, island), ids)
    conflict = ids != minimum[env, island]
    reason[env[conflict], island[conflict]] |= CONFLICT
    env, island, body = np.nonzero(frozen & (reason == 0)[..., None])
    ref = support[env, body]
    position = xpos[env, ref]
    before, current = xquat[env, ref].transpose(1, 0, 2)
    delta = _math.quat_mul(current, _math.quat_inv(before))
    delta = np.where(delta[:, :1] < 0, -delta, delta)
    axis, angle = _math.quat_to_axis_angle(delta)
    duration = step[env, None]
    velocity = (position[:, 1] - position[:, 0]) / duration
    omega = axis * (angle[:, None] / duration)
    relative = local_qvel[env, body]
    arm = _math.rotate(local_pos[env, body], current)
    result = sleep_commit.SleepState(*(field.copy() for field in state))
    result.xpos[env, body] = position[:, 1] + arm
    result.xquat[env, body] = _math.quat_mul(current, local_quat[env, body])
    result.qvel[env, body, :3] = velocity + np.cross(omega, arm) + _math.rotate(relative[:, :3], current)
    result.qvel[env, body, 3:] = omega + _math.rotate(relative[:, 3:], current)

    activity = np.zeros(shape + (2,), dtype)
    acceleration = np.zeros_like(activity)
    change = (np.concatenate((velocity, omega), axis=1) - previous_qvel[env, ref]) / duration
    for output, twist, limits, bit in ((activity, relative, (linear, angular), RELATIVE),
                                       (acceleration, change, (accel, spin), ACCELERATION)):
        norms = np.hypot.reduce(twist.reshape(-1, 2, 3), axis=2)
        output[env, body] = norms
        exceeded = (norms > np.stack(limits, axis=1)[env]).any(axis=1)
        reason[env[exceeded], island[exceeded]] |= bit
    sleeping = frozen.any(axis=2)
    reason[sleeping & (chosen & ~state.sleeping[:, None, :]).any(axis=2)] |= MIXED
    external = np.any(xfrc_applied != 0, axis=2)
    reason[sleeping & (chosen & external[:, None, :]).any(axis=2)] |= EXTERNAL
    wake = (chosen & (reason != 0)[..., None]).any(axis=1)
    result.sleeping[wake] = False
    result.qacc_warmstart[wake] = 0
    return MovingFrame(result, activity, acceleration, reason, wake, wake & state.sleeping)
