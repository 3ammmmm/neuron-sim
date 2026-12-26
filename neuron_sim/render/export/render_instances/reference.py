"""Batched instance transforms for external renderers."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RenderInstances:
    """C-order arrays with leading axes (environment, instance), in input order."""

    world: np.ndarray
    normal: np.ndarray
    instance_id: np.ndarray
    visible: np.ndarray


def run(xpos, xmat, bodyid, local_pos, local_mat, scale, instance_id, visible=None) -> RenderInstances:
    """Compose kinematics poses (E,B,3)/(E,B,3,3) with static instance rows.

    bodyid (I,) indexes bodies, with -1 for a fixed world-space instance.
    local_pos (I,3) and local_mat (I,3,3) are rigid mesh-to-body poses.
    For homogeneous columns, world (E,I,4,4) = body @ local @ diag(sx,sy,sz,1).
    normal (E,I,3,3) is the linear part's inverse transpose; normalize after
    application. Signed scales (I,3) reflect normals without a winding flip.
    A zero scale keeps the collapsed world matrix but zeros normal and hides
    the row. Integer instance_id (I,) and optional bool visible (I,) or (E,I)
    are returned as (E,I), including hidden rows. Visibility defaults to true.
    """
    if xpos.ndim != 3 or xpos.shape[-1] != 3 or xmat.shape != (*xpos.shape[:2], 3, 3):
        raise ValueError('expected xpos (E,B,3) and xmat (E,B,3,3)')
    nenv, nbody = xpos.shape[:2]
    count = bodyid.size
    if bodyid.shape != (count,) or bodyid.dtype.kind not in 'iu':
        raise ValueError('bodyid must be an integer vector')
    if np.any(bodyid < -1) or np.any(bodyid >= nbody):
        raise ValueError('bodyid outside [-1, nbody)')
    if instance_id.shape != (count,) or instance_id.dtype.kind not in 'iu':
        raise ValueError('instance_id must be an integer vector of length I')
    if local_pos.shape != (count, 3) or local_mat.shape != (count, 3, 3) or scale.shape != (count, 3):
        raise ValueError('expected local_pos (I,3), local_mat (I,3,3) and scale (I,3)')
    if xpos.dtype not in (np.float32, np.float64) or any(
            array.dtype != xpos.dtype for array in (xmat, local_pos, local_mat, scale)):
        raise TypeError('poses and scale must share float32 or float64 dtype')
    if not np.isfinite(scale).all():
        raise ValueError('scale must be finite')
    shape = (nenv, count)
    if visible is not None and (visible.shape not in ((count,), shape) or visible.dtype != np.bool_):
        raise ValueError('visible must be bool (I,) or (E,I)')

    world = np.zeros((*shape, 4, 4), dtype=xpos.dtype)
    world[..., 3, 3] = 1
    translation = world[..., :3, 3]
    translation[:] = local_pos
    rotation = np.broadcast_to(local_mat, (*shape, 3, 3)).copy()
    attached = bodyid != -1
    bodies = bodyid[attached]
    parent = xmat[:, bodies]
    rotation[:, attached] = parent @ local_mat[attached]
    translation[:, attached] = xpos[:, bodies] + (parent @ local_pos[attached, :, None])[..., 0]
    world[..., :3, :3] = rotation * scale[:, None, :]

    valid = np.all(scale != 0, axis=-1)
    normal = np.zeros_like(rotation)
    np.divide(rotation, scale[:, None, :], out=normal, where=valid[:, None, None])
    mask = np.broadcast_to(valid, shape).copy()
    if visible is not None:
        mask &= visible
    return RenderInstances(world, normal, np.broadcast_to(instance_id, shape).copy(), mask)
