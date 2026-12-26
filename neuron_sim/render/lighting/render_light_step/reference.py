"""Direct lighting of current-frame raster hits with current camlight poses."""

import numpy as np

from neuron_sim.runtime.layout_render import _hw
from neuron_sim.render.core.raster.static import check_supported, pixels
from neuron_sim.render.lighting.render_light_step.static import BINDING as BINDING
from neuron_sim.render.lighting.render_light_step.static import LIGHT_FIELDS, materials
from neuron_sim.render.core.material_lighting.reference import material_lighting
from neuron_sim.render.wiring import light_step, statics
from neuron_sim.render.wiring import render_msaa_resolve as msaa
from neuron_sim.types import Data, Model


def run(m: Model, d: Data) -> Data:
    """Replace only linear, unclipped RGB; no headlight, shadows or texture.

    Depth is axial, so the local ray with Z=-1 must not be normalized.
    Normals and both sets of poses are already in world coordinates.
    Active ambient colors form the shared irradiance of material_lighting.
    With a lighting insert or variant selected (model statics), light_step.run lights the frame.
    With sample positions selected (model statics), the frame is lit per sample and resolved by
    render_msaa_resolve.
    """
    m = m.cast(d.dtype)
    check_supported(m)
    height, width = _hw(m)
    shape = (d.nenv, m.ncam, height, width)
    if (d.raster_depth.shape != shape or d.raster_geomid.shape != shape
            or d.raster_normal.shape != (*shape, 3)):
        raise ValueError("expected raster surfaces matching (nenv,ncam,height,width)")
    if d.cam_xpos.shape != (*shape[:2], 3) or d.cam_xmat.shape != (*shape[:2], 3, 3):
        raise ValueError("expected one camera pose per frame")
    if np.any((d.raster_geomid < -1) | (d.raster_geomid >= m.ngeom)):
        raise ValueError("invalid raster_geomid")
    positions = statics.selected(m, 'samples')
    if positions is not None:
        return d.replace(raster_rgb=msaa.run(m, d, positions))
    if light_step.selected(m):
        return d.replace(raster_rgb=light_step.run(m, d))

    tiles, directions = pixels(m)
    base, specular, shininess = materials(m)
    lights = {name: getattr(m, name) for name in LIGHT_FIELDS}
    ambient = m.light_ambient[m.light_active].sum(axis=0)
    flat = (*shape[:2], height * width)
    depth = d.raster_depth.reshape(flat)
    geomid = d.raster_geomid.reshape(flat)
    normal = d.raster_normal.reshape(*flat, 3)
    rgb = np.empty((*flat, 3), dtype=d.dtype)
    for tile, lanes in enumerate(tiles.valid):
        indices = tiles.indices[tile, lanes]
        ids = geomid[..., indices]
        axial = depth[..., indices]
        valid = (ids >= 0) & (axial >= 0)
        world = np.einsum('ecij,cpj->ecpi', d.cam_xmat, directions[:, tile, lanes])
        offset = world * np.where(valid, axial, 0)[..., None]
        position = d.cam_xpos[:, :, None, :] + offset
        rgb[..., indices, :], _ = material_lighting(
            position, normal[..., indices, :], -offset, valid, base[ids], specular[ids], shininess[ids],
            texture_rgb=np.broadcast_to(d.dtype.type(1), position.shape),
            sampled=np.broadcast_to(False, valid.shape), visibility=np.broadcast_to(True, (*valid.shape, m.nlight)),
            ambient=ambient, light_xpos=d.light_xpos, light_xdir=d.light_xdir, **lights,
        )
    return d.replace(raster_rgb=rgb.reshape(*shape, 3))
