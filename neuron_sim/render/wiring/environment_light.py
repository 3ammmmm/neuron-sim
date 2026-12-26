"""Light of a latitude-longitude environment map added to the frame after the step, on the surface the step
published."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame


def run(raster_rgb, raster_depth, raster_geomid, raster_normal, render_rgb, render_depth, render_geomid, stat, sim,
        cam_xpos, cam_xmat, device, levels, env_xmat, roughness):
    """Add the ``environment_light`` RGB of the map (mip ``levels`` (H,W,3) finest first, rotation (3,3) or
    (E,3,3), ``roughness`` per MJCF geom or one value) to the frame. The term runs the NumPy reference of
    environment_light on the host on every device it is attached on (reference and sim; trainium refuses the
    term). The operator's kernel form is environment_lighting, called by name with the same arguments on
    float32 fields: ``ns.ops.run('environment_lighting', ..., device='simulator')``. It returns a dict with
    the keys diffuse, specular, rgb and hit, where the reference returns the tuple (diffuse, specular, rgb,
    hit)."""
    rgb, depth, geomid = frame.base('environment_light', stat, (raster_rgb, raster_depth, raster_geomid),
                                    (render_rgb, render_depth, render_geomid))
    dtype, model = rgb.dtype, sim._model
    hit = frame.surface(model, raster_depth, raster_geomid, cam_xpos, cam_xmat)
    rough = frame.per_geom(roughness, raster_geomid, model.ngeom, dtype, model)
    _, _, light, _ = ops.reference('environment_light')(
        raster_normal, hit.view, hit.valid, hit.base_rgb, hit.specular, rough, np.asarray(env_xmat, dtype),
        tuple(np.asarray(level) for level in levels))
    return {'rgb': rgb + light.astype(dtype, copy=False), 'depth': depth, 'geomid': geomid}
