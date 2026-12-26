"""Diffuse light of an environment cubemap added to the frame after the step, on the surface the step published."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame


def run(raster_rgb, raster_depth, raster_geomid, raster_normal, render_rgb, render_depth, render_geomid, stat, sim,
        cam_xpos, cam_xmat, device, cubemap, face_valid, env_xmat):
    """Add the surface colour times the ``environment_diffuse`` irradiance of the cubemap ((6,N,N,3) or
    (E,6,N,N,3), faces (6,) or (E,6), rotation (3,3) or (E,3,3)) to the frame.

    The irradiance is applied as the step applies its ambient irradiance (material_lighting: surface colour
    times irradiance).
    """
    rgb, depth, geomid = frame.base('environment_diffuse', stat, (raster_rgb, raster_depth, raster_geomid),
                                    (render_rgb, render_depth, render_geomid))
    dtype = rgb.dtype
    hit = frame.surface(sim._model, raster_depth, raster_geomid, cam_xpos, cam_xmat)
    _, irradiance, _ = ops.run('environment_diffuse', np.asarray(cubemap, dtype), np.asarray(face_valid, bool),
                               np.asarray(env_xmat, dtype), raster_normal, hit.valid, device=device)
    return {'rgb': rgb + hit.base_rgb * irradiance.astype(dtype, copy=False), 'depth': depth, 'geomid': geomid}
