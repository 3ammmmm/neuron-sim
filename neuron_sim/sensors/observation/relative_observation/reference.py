"""Single-frame observations in per-environment moving frames."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class RelativeObservation(NamedTuple):
    pos: np.ndarray
    quat: np.ndarray
    linvel: np.ndarray
    angvel: np.ndarray
    valid: np.ndarray
    obs: np.ndarray


def _ids(name, values, lower, upper, shape=None):
    values = np.asarray(values)
    if values.ndim != 1 or (shape is not None and values.shape != shape):
        raise ValueError(f"invalid {name} shape")
    if values.dtype.kind not in "iu" and (values.size or shape is not None):
        raise ValueError(f"{name} must contain integers")
    if np.any(values < lower) or np.any(values >= upper):
        raise IndexError(f"{name} out of range")
    return values.astype(np.intp, copy=False)


def relative_observation(xpos, xquat, linvel, angvel, ref_id, body_id, *, body_valid=None, reset_ids=()):
    """Observe one body per environment from one world-space snapshot.

    Inputs (E, B, 3) are positions and velocities at body origins, and
    (E, B, 4) unit wxyz quaternions map body axes into world axes. Both
    ID vectors have shape (E,); ref_id=-1 denotes the fixed world frame.
    Missing bodies (false in body_valid[E, B], nonfinite data or zero
    quaternion) and reset rows invalidate this frame only. Invalid rows
    are zero throughout obs[E, 13] = [pos, quat, linvel, angvel].
    """
    if xpos.ndim != 3 or xpos.shape[-1] != 3 or xpos.dtype not in (np.float32, np.float64):
        raise ValueError("xpos must be a float32 or float64 (E, B, 3) array")
    nenv, nbody, _ = xpos.shape
    for field, width in ((xquat, 4), (linvel, 3), (angvel, 3)):
        if field.shape != (nenv, nbody, width) or field.dtype != xpos.dtype:
            raise ValueError("inconsistent body state shape or precision")
    ref_id = _ids("ref_id", ref_id, -1, nbody, (nenv,))
    body_id = _ids("body_id", body_id, 0, nbody, (nenv,))
    reset = _ids("reset_ids", reset_ids, 0, nenv)
    rows = np.arange(nenv)
    world = ref_id == -1
    reference = np.where(world, body_id, ref_id)
    valid = np.ones(nenv, dtype=bool)
    if body_valid is not None:
        if body_valid.shape != (nenv, nbody) or body_valid.dtype != np.bool_:
            raise ValueError("body_valid must be a boolean (E, B) array")
        valid &= body_valid[rows, body_id] & body_valid[rows, reference]
    valid[reset] = False

    def gather(field, origin=0):
        target = field[rows, body_id]
        base = field[rows, reference]
        base[world] = origin
        valid[:] &= np.isfinite(target).all(axis=1) & np.isfinite(base).all(axis=1)
        return target, base

    pos, ref_pos = gather(xpos)
    quat, ref_quat = gather(xquat, (1, 0, 0, 0))
    linear, ref_linear = gather(linvel)
    angular, ref_angular = gather(angvel)
    valid &= quat.any(axis=1) & ref_quat.any(axis=1)

    obs = np.zeros((nenv, 13), dtype=xpos.dtype)
    inverse = _math.quat_inv(ref_quat[valid])
    offset = pos[valid] - ref_pos[valid]
    transport = np.cross(ref_angular[valid], offset)
    obs[valid, :3] = _math.rotate(offset, inverse)
    obs[valid, 3:7] = _math.quat_mul(inverse, quat[valid])
    obs[valid, 7:10] = _math.rotate(linear[valid] - ref_linear[valid] - transport, inverse)
    obs[valid, 10:] = _math.rotate(angular[valid] - ref_angular[valid], inverse)
    return RelativeObservation(obs[:, :3], obs[:, 3:7], obs[:, 7:10], obs[:, 10:], valid, obs)
