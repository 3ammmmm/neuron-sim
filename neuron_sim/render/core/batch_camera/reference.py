"""All environments and cameras share the raster reference's frame axes."""

from dataclasses import replace

import numpy as np

from neuron_sim.runtime.layout_render import BIN_CAPACITY, RENDER_SEGMENTS, _hw
from neuron_sim.render.core.batch_camera.static import BINDING as BINDING
from neuron_sim.render.core.batch_camera.static import prepare_terrain
from neuron_sim.render.core.raster import reference as raster
from neuron_sim.types import GeomType


def _visible_scene(model, data):
    """Reject only terrain AABBs wholly outside a plane of every viewing pyramid."""
    mesh = prepare_terrain(model)
    terrain = np.flatnonzero((model.geom_type == GeomType.HFIELD) & (mesh.geom_trinum > BIN_CAPACITY))
    if not len(terrain):
        return model
    height, width = _hw(model)
    slope = np.tan(np.deg2rad(model.cam_fovy) * .5)
    planes = np.zeros((model.ncam, 4, 3), model.dtype)
    planes[:, :2, 0] = planes[:, 2:, 1] = (1, -1)
    planes[:, :2, 2] = -slope[:, None] * width / height
    planes[:, 2:, 2] = -slope[:, None]
    world = np.einsum('ecij,ckj->ecki', data.cam_xmat, planes)
    keep = np.ones(mesh.ntri, bool)
    for geom in terrain:
        axes = np.einsum('ecki,eij->eckj', world, data.geom_xmat[:, geom])
        delta = data.geom_xpos[:, None, geom] - data.cam_xpos
        offset = np.einsum('ecki,eci->eck', world, delta)
        begin = mesh.geom_triadr[geom]
        end = begin + mesh.geom_trinum[geom]
        for start in range(begin, end, 4096):
            section = slice(start, min(start + 4096, end))
            vertices = mesh.tri_vert[section]
            low, high = vertices.min(axis=1), vertices.max(axis=1)
            center, radius = (high + low) * .5, (high - low) * .5
            reach = np.einsum('ecki,ti->eckt', axes, center) + offset[..., None]
            reach += np.einsum('ecki,ti->eckt', np.abs(axes), radius)
            margin = 32 * np.finfo(model.dtype).eps * (1 + abs(offset[..., None]) + np.max(abs(vertices)))
            keep[section] = np.any(np.all(reach >= -margin, axis=2), axis=(0, 1))
    ids = mesh.tri_geom[keep]
    counts = np.bincount(ids, minlength=model.ngeom).astype(np.int32)
    clipped = replace(mesh, tri_geom=ids, geom_trinum=counts, geom_triadr=counts.cumsum(dtype=np.int32) - counts,
                      tri_vert=mesh.tri_vert[keep], tri_normal=mesh.tri_normal[keep], tri_rgb=mesh.tri_rgb[keep])
    scene = replace(model)
    scene.cache(('render_mesh', RENDER_SEGMENTS), lambda: clipped)
    return scene


def run(model, data):
    """Render every camera; step raster variants (model statics such as clip) are not applied."""
    if not model.ncam or not data.nenv:
        return data
    if model.nhfield:
        model = _visible_scene(model.cast(data.dtype), data)
    return raster._render(model, data)
