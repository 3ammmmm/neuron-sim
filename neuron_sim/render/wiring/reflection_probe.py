"""Local reflections of placed cubemap probes added to the frame after the step, on the surface the step
published."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame


def run(raster_rgb, raster_depth, raster_geomid, raster_normal, render_rgb, render_depth, render_geomid, stat, sim,
        cam_xpos, cam_xmat, device, probe_xpos, probe_xmat, size, capture, blend, cubemaps, fallback):
    """Add the surface specular coefficient times the ``reflection_probe`` RGB of the probes (poses, half sizes,
    capture offsets and blend widths per probe, cubemaps (P,6,N,N,3), fallback RGB) to the frame.

    The reflection is weighted as environment_light weights its specular light (material specular times
    the reflected light).
    """
    rgb, depth, geomid = frame.base('reflection_probe', stat, (raster_rgb, raster_depth, raster_geomid),
                                    (render_rgb, render_depth, render_geomid))
    dtype = rgb.dtype
    hit = frame.surface(sim._model, raster_depth, raster_geomid, cam_xpos, cam_xmat)
    result = ops.run('reflection_probe', hit.position, raster_normal, hit.view, hit.valid,
                     *(np.asarray(value, dtype) for value in (probe_xpos, probe_xmat, size, capture, blend)),
                     np.asarray(cubemaps), np.asarray(fallback, dtype), device=device)
    added = hit.specular[..., None] * result.rgb.astype(dtype, copy=False)
    return {'rgb': rgb + added, 'depth': depth, 'geomid': geomid}
