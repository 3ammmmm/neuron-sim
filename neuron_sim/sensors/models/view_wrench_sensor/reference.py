"""Batched force and torque readings at body-fixed sensor mounts."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class WrenchSensorResult(NamedTuple):
    raw: np.ndarray
    calibrated: np.ndarray
    saturated: np.ndarray


def view_wrench_sensor(force, torque, point, xpos, xquat, source_id, body_id,
                       mount_pos, mount_quat, matrix, zero, bounds) -> WrenchSensorResult:
    """Read world-frame force and torque about point, each (E,N,3).

    Integer source_id[S] and body_id[S] select loads and body poses
    xpos[E,B,3], xquat[E,B,4]. Mount poses (S,3), (S,4) are body-local.
    Quaternions are unit wxyz, local to parent. Floats share one precision.
    All outputs are (E,S,6), force xyz then torque xyz. Apply matrix[S,6,6]
    to raw minus zero[S,6], then clip to bounds[S,6,2]; only strict
    violations set the corresponding saturation bits.
    """
    if force.ndim != 3 or force.shape[-1] != 3 or force.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 force (E,N,3)')
    nenv, nsource, _ = force.shape
    if xpos.ndim != 3:
        raise ValueError('expected xpos (E,B,3)')
    nbody = xpos.shape[1]
    source_id, body_id = np.asarray(source_id), np.asarray(body_id)
    nsensor = source_id.size
    for ids, count in ((source_id, nsource), (body_id, nbody)):
        if (ids.shape != (nsensor,) or ids.dtype.kind not in 'iu'
                or np.any(ids < 0) or np.any(ids >= count)):
            raise ValueError('invalid sensor binding')
    for value, shape in ((torque, force.shape), (point, force.shape), (xpos, (nenv, nbody, 3)),
                         (xquat, (nenv, nbody, 4)), (mount_pos, (nsensor, 3)),
                         (mount_quat, (nsensor, 4)), (matrix, (nsensor, 6, 6)),
                         (zero, (nsensor, 6)), (bounds, (nsensor, 6, 2))):
        if value.shape != shape or value.dtype != force.dtype:
            raise ValueError(f'expected shape {shape} and dtype {force.dtype}')
    lower, upper = bounds[..., 0], bounds[..., 1]
    if not np.isfinite(bounds).all() or np.any(lower >= upper):
        raise ValueError('expected finite increasing channel bounds')

    body_quat = xquat[:, body_id]
    origin = xpos[:, body_id] + _math.rotate(mount_pos, body_quat)
    world_to_sensor = _math.quat_inv(_math.quat_mul(body_quat, mount_quat))
    load = force[:, source_id]
    moment = torque[:, source_id] + np.cross(point[:, source_id] - origin, load)
    raw = np.concatenate((_math.rotate(load, world_to_sensor),
                          _math.rotate(moment, world_to_sensor)), axis=-1)
    reading = np.einsum('sij,esj->esi', matrix, raw - zero)
    saturated = (reading < lower) | (reading > upper)
    return WrenchSensorResult(raw, np.clip(reading, lower, upper), saturated)
