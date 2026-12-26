"""Direct light of rectangular emitters added to the frame after the step, on the surface the step published."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame


def run(raster_rgb, raster_depth, raster_geomid, raster_normal, render_rgb, render_depth, render_geomid, stat, sim,
        cam_xpos, cam_xmat, device, light_xpos, light_u, light_v, light_diffuse, light_specular, pattern):
    """Add ``area_lighting`` of the emitters (centres and half-edges (L,3) or (E,L,3), radiances (L,3),
    sample pattern (S,2)) to the frame; every sample is unoccluded."""
    rgb, depth, geomid = frame.base('area_lighting', stat, (raster_rgb, raster_depth, raster_geomid),
                                    (render_rgb, render_depth, render_geomid))
    dtype, nenv = rgb.dtype, rgb.shape[0]
    hit = frame.surface(sim._model, raster_depth, raster_geomid, cam_xpos, cam_xmat)
    centre, edge_u, edge_v = (frame.per_env(value, nenv, dtype, 2) for value in (light_xpos, light_u, light_v))
    pattern = np.asarray(pattern, dtype)
    visibility = np.ones((*hit.valid.shape, centre.shape[1], len(pattern)), dtype)
    result = ops.run('area_lighting', hit.position, raster_normal, hit.view, hit.valid, hit.base_rgb, hit.specular,
                     hit.shininess, light_xpos=centre, light_u=edge_u, light_v=edge_v,
                     light_diffuse=np.asarray(light_diffuse, dtype), light_specular=np.asarray(light_specular, dtype),
                     pattern=pattern, visibility=visibility, device=device)
    return {'rgb': rgb + result.rgb.astype(dtype, copy=False), 'depth': depth, 'geomid': geomid}
