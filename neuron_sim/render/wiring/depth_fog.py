"""Height-falloff fog along the camera rays of the frame after the step, blended into its linear RGB."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame


def run(raster_rgb, raster_depth, raster_geomid, render_rgb, render_depth, render_geomid, stat, sim, cam_xpos,
        cam_xmat, device, density, fog_rgb, background_rgb, far, falloff, height):
    """Fog the frame along the raster's own pixel rays; the medium parameters are those of ``depth_fog``."""
    rgb, depth, geomid = frame.base('depth_fog', stat, (raster_rgb, raster_depth, raster_geomid),
                                    (render_rgb, render_depth, render_geomid))
    rays = frame.rays(sim._model.cast(rgb.dtype))
    result = ops.run('depth_fog', cam_xpos, cam_xmat, np.asarray(rays, rgb.dtype), depth, geomid, rgb,
                     density=density, fog_rgb=fog_rgb, background_rgb=background_rgb, far=far, falloff=falloff,
                     height=height, device=device)
    return {'rgb': result.linear_rgb.astype(rgb.dtype, copy=False), 'depth': depth, 'geomid': geomid}
