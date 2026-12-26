"""Indirect light of a world lattice of probes added to the frame after the step, on the surface the step
published."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame


def run(raster_rgb, raster_depth, raster_geomid, raster_normal, render_rgb, render_depth, render_geomid, stat, sim,
        cam_xpos, cam_xmat, device, origin, spacing, coeff, probe_valid, occlusion):
    """Add the surface colour times the ``light_probe_grid`` light of the lattice (origin and spacing (3,),
    probes (X,Y,Z) or (E,X,Y,Z), coefficients appending (4,3)) to the frame.

    The probe light is applied as the step applies its ambient irradiance (material_lighting: surface colour
    times irradiance).
    """
    rgb, depth, geomid = frame.base('light_probe_grid', stat, (raster_rgb, raster_depth, raster_geomid),
                                    (render_rgb, render_depth, render_geomid))
    dtype = rgb.dtype
    hit = frame.surface(sim._model, raster_depth, raster_geomid, cam_xpos, cam_xmat)
    light, _ = ops.run('light_probe_grid', np.asarray(origin, dtype), np.asarray(spacing, dtype),
                       np.asarray(coeff, dtype), np.asarray(probe_valid, bool), np.asarray(occlusion, dtype),
                       hit.position, raster_normal, hit.valid, device=device)
    return {'rgb': rgb + hit.base_rgb * light.astype(dtype, copy=False), 'depth': depth, 'geomid': geomid}
