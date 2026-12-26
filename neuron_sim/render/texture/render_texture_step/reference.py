"""Modulate the current raster frame by its winning geoms' RGB textures."""

import numpy as np

from neuron_sim.runtime.layout_render import _hw
from neuron_sim.render.texture.render_texture_step.static import BINDING as BINDING
from neuron_sim.render.texture.render_texture_step.static import texture_resources
from neuron_sim.render.texture.texture_mip_sample.reference import sample_texture_mip
from neuron_sim.render.wiring import texture_step


def run(m, d):
    """UV is final normalized (column, row), top left origin, clamped to edge centres.

    Missing textures or nonfinite UV leave lit hits unchanged. Misses are black.
    With a texture lookup selected (model statics), texture_step.run gives the colour of each hit.
    """
    geom, uv, base = d.raster_geomid, d.raster_uv, d.raster_rgb
    shape = (d.nenv, m.ncam, *_hw(m))
    if geom.shape != shape or uv.shape != (*shape, 2) or base.shape != (*shape, 3):
        raise ValueError('expected matching environment, camera, row and column axes with UV and RGB tails')
    if geom.dtype != np.int32 or uv.dtype != d.dtype or base.dtype != d.dtype:
        raise TypeError('expected int32 raster_geomid and frame precision UV and RGB')

    hit = (geom >= 0) & (geom < m.ngeom)
    if texture_step.selected(m):
        color, sampled = texture_step.run(m, d, hit)
    else:
        resources = texture_resources(m)
        texid = np.full_like(geom, -1)
        texid[hit] = resources.geom_texture[geom[hit]]
        color, sampled = sample_texture_mip(resources.layout, resources.textures, texid, uv,
                                            np.zeros(shape, dtype=d.dtype), hit)
    rgb = np.where(hit[..., None], base, 0)
    rgb[sampled] *= color[sampled]
    return d.replace(raster_rgb=rgb)
