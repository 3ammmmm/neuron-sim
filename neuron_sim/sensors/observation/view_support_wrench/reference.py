"""Grouped support loads from measured world-frame point wrenches."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class SupportWrench(NamedTuple):
    force: np.ndarray
    moment: np.ndarray
    normal_load: np.ndarray
    center: np.ndarray
    tangent: np.ndarray
    residual: np.ndarray
    center_valid: np.ndarray
    count: np.ndarray


def view_support_wrench(pos, force, torque, group, origin, quat, *, ngroup, valid=None):
    """Reduce (env, channel, 3) world vectors; torque is about pos.

    origin (env, 3) and unit wxyz quat (env, 4) place the plane in world.
    All real arrays share float32 or float64. Integer group IDs and optional
    boolean valid have shape (channel,) or (env, channel). Masked channels
    and channels with any nonfinite reading are omitted, including their IDs.

    Results are indexed by (env, group), in plane coordinates (+z normal).
    moment is about origin. For zero signed normal load, center is invalid
    and set to zero, leaving the entire moment as residual. Empty groups
    have count zero and all numeric results zero.
    """
    pos, force, torque, origin, quat = map(np.asarray, (pos, force, torque, origin, quat))
    if pos.ndim != 3 or pos.shape[-1] != 3 or force.shape != pos.shape or torque.shape != pos.shape:
        raise ValueError("pos, force and torque must have shape (env, channel, 3)")
    nenv, nchannel = pos.shape[:2]
    if origin.shape != (nenv, 3) or quat.shape != (nenv, 4):
        raise ValueError("expected one origin and quaternion per environment")
    if pos.dtype not in (np.float32, np.float64) or any(
        array.dtype != pos.dtype for array in (force, torque, origin, quat)
    ):
        raise TypeError("all real arrays must share float32 or float64 dtype")
    if not np.isfinite(origin).all() or not np.allclose(
        np.sum(quat * quat, axis=-1), 1, rtol=0, atol=16 * np.finfo(pos.dtype).eps
    ):
        raise ValueError("expected finite origins and unit quaternions")
    if isinstance(ngroup, bool) or not isinstance(ngroup, (int, np.integer)) or ngroup < 0:
        raise ValueError("ngroup must be a nonnegative integer")
    group = np.asarray(group)
    valid = np.ones(nchannel, dtype=bool) if valid is None else np.asarray(valid)
    if group.dtype.kind not in "iu" or valid.dtype != np.bool_:
        raise TypeError("expected integer group and boolean valid")
    if any(array.shape not in ((nchannel,), (nenv, nchannel)) for array in (group, valid)):
        raise ValueError("expected shared or per-environment channel metadata")

    active = np.broadcast_to(valid, pos.shape[:2]).copy()
    for array in (pos, force, torque):
        active &= np.isfinite(array).all(axis=-1)
    env, channel = np.nonzero(active)
    ids = np.broadcast_to(group, active.shape)[env, channel]
    if np.any(ids < 0) or np.any(ids >= ngroup):
        raise IndexError("active group ID out of range")

    count = np.zeros((nenv, ngroup), dtype=np.intp)
    total = np.zeros((*count.shape, 3), dtype=pos.dtype)
    moment = np.zeros_like(total)
    loads = force[env, channel]
    arm = pos[env, channel] - origin[env]
    np.add.at(count, (env, ids), 1)
    np.add.at(total, (env, ids), loads)
    np.add.at(moment, (env, ids), torque[env, channel] + np.cross(arm, loads))

    rotation = _math.quat_to_mat(quat)
    total = total @ rotation
    moment = moment @ rotation
    normal = total[..., 2].copy()
    supported = normal != 0
    center = np.zeros_like(total)
    np.divide(-moment[..., 1], normal, out=center[..., 0], where=supported)
    np.divide(moment[..., 0], normal, out=center[..., 1], where=supported)
    tangent = total.copy()
    tangent[..., 2] = 0
    residual = moment - np.cross(center, total)
    return SupportWrench(total, moment, normal, center, tangent, residual, supported, count)
