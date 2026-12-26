"""Instantaneous loads from moving, oriented boxes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class SpatialLoads(NamedTuple):
    active: np.ndarray
    region_coord: np.ndarray
    weight: np.ndarray
    point_force: np.ndarray
    xfrc_applied: np.ndarray


def spatial_load_regions(step, start, stop, region_pos, region_quat, inner, outer, local_force,
                         body_id, local_pos, xpos, xquat, xipos):
    """Evaluate one frame without mutating poses or collision geometry.

    Integer step (E,) selects [start, stop) per region (E,R). Region and
    body (E,B) poses use world positions and unit wxyz quaternions. Each
    sample (E,P) specifies a non-world body and a point in its local frame.
    All vectors have a trailing xyz axis and share float32 or float64.

    Region coordinates (E,R,P,3) are reported even outside the interval.
    Weight (E,R,P) is zero when inactive, otherwise the product of cubic
    fades between nested box half-extents (0 <= inner < outer per axis).
    Overlapping local_force vectors rotate to world and add without
    normalization per sample (E,P,3). Body totals (E,B,6) contain world
    force then world torque about xipos. Invalid ranges reject the batch.
    """
    nenv, nbody, width = xpos.shape
    dtype = xpos.dtype
    if width != 3 or dtype not in (np.float32, np.float64):
        raise ValueError("expected float32 or float64 body positions")
    if step.shape != (nenv,) or start.shape != stop.shape or any(
        table.ndim != 2 or table.shape[0] != nenv for table in (start, body_id)
    ) or any(field.dtype.kind not in 'iu' for field in (step, start, stop, body_id)):
        raise ValueError("expected integer steps, region intervals and sample body ids")
    if np.any(body_id <= 0) or np.any(body_id >= nbody):
        raise ValueError("samples require valid non-world bodies")
    for shape, fields in ((xpos.shape, (xpos, xipos)), ((nenv, nbody, 4), (xquat,)),
                          (body_id.shape + (3,), (local_pos,)), (start.shape + (4,), (region_quat,)),
                          (start.shape + (3,), (region_pos, inner, outer, local_force))):
        for field in fields:
            if field.shape != shape or field.dtype != dtype or not np.isfinite(field).all():
                raise ValueError("inconsistent shape, precision or nonfinite vector")
    if np.any(start > stop) or np.any(inner < 0) or np.any(inner >= outer):
        raise ValueError("expected start <= stop and 0 <= inner < outer")
    for quat in (xquat, region_quat):
        if np.any(np.abs(np.sum(quat * quat, axis=-1) - 1) > 16 * np.finfo(dtype).eps):
            raise ValueError("expected unit wxyz quaternions")

    target = np.arange(nenv)[:, None], body_id
    offset = _math.rotate(local_pos, xquat[target])
    point = xpos[target] + offset
    rotation = _math.quat_to_mat(region_quat)
    delta = point[:, None] - region_pos[:, :, None]
    region_coord = delta @ rotation
    distance = np.abs(region_coord)
    span = (outer - inner)[:, :, None]
    fade = np.clip(outer[:, :, None] - distance, 0, span) / span
    active = (start <= step[:, None]) & (step[:, None] < stop)
    weight = np.prod(fade * fade * (3 - 2 * fade), axis=-1) * active[..., None]
    world_force = (rotation @ local_force[..., None])[..., 0]
    point_force = np.sum(weight[..., None] * world_force[:, :, None], axis=1)
    arm = (xpos[target] - xipos[target]) + offset
    torque = np.cross(arm, point_force)
    xfrc_applied = np.zeros((nenv, nbody, 6), dtype=dtype)
    np.add.at(xfrc_applied, target, np.concatenate((point_force, torque), axis=-1))
    return SpatialLoads(active, region_coord, weight, point_force, xfrc_applied)
