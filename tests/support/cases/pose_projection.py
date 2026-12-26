"""Reconstruct pinhole samples from published world poses, without raster helpers."""

from typing import NamedTuple

import numpy as np


class Projection(NamedTuple):
    world: np.ndarray
    camera: np.ndarray
    xy: np.ndarray


def transforms(pose, kind, ids):
    slots = {(obj.kind, obj.model_id): slot for slot, obj in enumerate(pose.objects)}
    selected = [slots[kind, int(index)] for index in ids]
    return pose.render_xpos[:, selected], pose.render_xmat[:, selected]


def project(model, pose, geom_ids, local):
    """Map [geom,point,3] to continuous top-left image coordinates [env,cam,geom,point,2]."""
    centers, axes = transforms(pose, 'geom', geom_ids)
    eyes, views = transforms(pose, 'cam', range(model.ncam))
    world = centers[:, :, None] + local @ axes.swapaxes(-1, -2)
    camera = (world[:, None] - eyes[:, :, None, None]) @ views[:, :, None]
    assert np.all(camera[..., 2] < 0)
    size = model.cam_resolution.astype(camera.dtype)
    focal = size[:, 1] / (2 * np.tan(np.deg2rad(model.cam_fovy) / 2))
    scale = np.stack((focal, -focal), axis=-1)
    xy = size[:, None, None] / 2 + camera[..., :2] / -camera[..., 2:] * scale[:, None, None]
    return Projection(world, camera, xy)


def triangle_coefficients(camera, resolution, fovy):
    """First tile: map (pixel x,y,1) to three barycentrics/depth and inverse depth."""
    width, height = resolution
    pitch = 2 * np.tan(np.deg2rad(fovy) / 2) / height
    rays = np.array([[pitch, 0, -width * pitch / 2], [0, -pitch, height * pitch / 2], [0, 0, -1]])
    faces = camera[..., [[0, 1, 2], [0, 2, 3]], :]
    edges = np.linalg.inv(faces.swapaxes(-1, -2)) @ rays
    return np.concatenate((edges, edges.sum(axis=-2, keepdims=True)), axis=-2)
