"""Exchange the world coordinates of a batched external-renderer frame."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.export.render_instances.reference import RenderInstances


class RenderBasisExchange(NamedTuple):
    transform: np.ndarray
    normal: np.ndarray
    reverse_winding: np.ndarray
    instance_id: np.ndarray
    view: np.ndarray
    camera_id: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray


def _identity(ids, active):
    ids = np.broadcast_to(ids, active.shape)
    if ids.dtype.kind not in 'iu' or np.any(ids[active] < 0) or np.any(ids[active] > np.iinfo(np.int64).max):
        raise ValueError('active IDs must be nonnegative integers fitting int64')
    return np.where(active, ids.astype(np.int64), -1)


def render_basis_exchange(instances: RenderInstances, view, camera_id, linear_velocity, angular_velocity,
                          basis, length_scale, camera_active=True) -> RenderBasisExchange:
    """Change world units and axes, keeping mesh and camera-local coordinates fixed.

    For column vectors, external position = length_scale * basis @ position.
    Orthogonal basis and positive external units per source unit broadcast to
    (E,3,3) and (E,). World-to-camera view (E,C,4,4) retains the original
    projection and clipping distances. Both world velocities are (E,I,3).
    Reverse triangle order for negative total orientation, including mesh scale.
    IDs are scoped to each environment. Hidden instances and inactive cameras
    have ID -1, zero numeric payload and no winding reversal; slots never move.
    """
    world = instances.world
    dtype = world.dtype
    nenv, count = world.shape[:2]
    shape = (nenv, count)
    active = instances.visible
    if (world.shape != (*shape, 4, 4) or instances.normal.shape != (*shape, 3, 3)
            or active.shape != shape or active.dtype != np.bool_ or instances.instance_id.shape != shape
            or linear_velocity.shape != (*shape, 3) or angular_velocity.shape != (*shape, 3)):
        raise ValueError('inconsistent instance or velocity shapes')
    if view.ndim != 4 or view.shape[0] != nenv or view.shape[-2:] != (4, 4):
        raise ValueError('expected view (E,C,4,4)')
    if dtype not in (np.float32, np.float64) or any(
            field.dtype != dtype for field in (instances.normal, view, linear_velocity, angular_velocity)):
        raise TypeError('frame inputs must share float32 or float64 precision')
    cameras = np.broadcast_to(np.asarray(camera_active, bool), view.shape[:2])
    instance_id = _identity(instances.instance_id, active)
    camera_id = _identity(camera_id, cameras)
    axes = np.broadcast_to(np.asarray(basis, dtype), (nenv, 3, 3))
    scale = np.broadcast_to(np.asarray(length_scale, dtype), (nenv,))
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError('length_scale must be finite and positive')
    transpose = axes.swapaxes(-1, -2)
    if not np.isfinite(axes).all() or not np.all(
            abs(transpose @ axes - np.eye(3, dtype=dtype)) <= 16 * np.finfo(dtype).eps):
        raise ValueError('basis must be orthogonal')

    mirrored = np.linalg.det(axes) < 0
    rotation = axes[:, None]
    units = scale[:, None, None, None]
    mask = active[..., None, None]
    transform = np.where(mask, world, 0)
    transform[..., :3, :] = units * (rotation @ transform[..., :3, :])
    normal = (rotation @ np.where(mask, instances.normal, 0)) / units
    reflected = np.linalg.slogdet(world[..., :3, :3][active])[0] < 0
    reverse = np.zeros(shape, bool)
    reverse[active] = reflected ^ np.broadcast_to(mirrored[:, None], shape)[active]
    external_view = np.where(cameras[..., None, None], view, 0)
    external_view[..., :3] = (external_view[..., :3] @ transpose[:, None]) / units
    linear = (np.where(active[..., None], linear_velocity, 0) @ transpose) * scale[:, None, None]
    angular = np.where(active[..., None], angular_velocity, 0) @ transpose
    angular[mirrored] *= -1
    return RenderBasisExchange(transform, normal, reverse, instance_id, external_view, camera_id, linear, angular)
