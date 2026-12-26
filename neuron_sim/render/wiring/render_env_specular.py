"""Specular light of a prefiltered environment cubemap added to the frame after the step, on the surface the
step published."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame


def run(raster_rgb, raster_depth, raster_geomid, raster_normal, render_rgb, render_depth, render_geomid, stat, sim,
        cam_xpos, cam_xmat, device, levels, roughness, metallic):
    """Add the ``render_env_specular`` specular RGB of the cubemap (``levels`` (6,N,N,3) finest first;
    ``roughness`` and ``metallic`` per MJCF geom or one value) to the frame.

    Only the specular light is added; the diffuse weight it returns is not applied to the frame.
    """
    rgb, depth, geomid = frame.base('render_env_specular', stat, (raster_rgb, raster_depth, raster_geomid),
                                    (render_rgb, render_depth, render_geomid))
    dtype, model = rgb.dtype, sim._model
    hit = frame.surface(model, raster_depth, raster_geomid, cam_xpos, cam_xmat)
    rough, metal = (frame.per_geom(value, raster_geomid, model.ngeom, dtype, model)
                    for value in (roughness, metallic))
    result = ops.run('render_env_specular', raster_normal, hit.view, rough, metal, hit.base_rgb, hit.valid,
                     tuple(np.asarray(level) for level in levels), device=device)
    return {'rgb': rgb + result.specular.astype(dtype, copy=False), 'depth': depth, 'geomid': geomid}
