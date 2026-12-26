"""Camera auto-exposure of the frame after the step, adapting the gain kept in ``render_exposure``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame


def run(raster_rgb, raster_depth, raster_geomid, render_rgb, render_depth, render_geomid, stat, exposure,
        exposure_time, time, opt, device, low, high, min_exposure, max_exposure, tau_bright, tau_dark):
    """Meter the frame and adapt the previous gains over one step; snap where the history does not continue."""
    rgb, _, geomid = frame.base('auto_exposure', stat, (raster_rgb, raster_depth, raster_geomid),
                                (render_rgb, render_depth, render_geomid))
    reset = np.broadcast_to(frame.times(time, exposure_time)[:, None], exposure.shape)
    result = ops.run('auto_exposure', rgb, geomid >= 0, exposure, dt=opt.timestep, reset=reset, low=low,
                     high=high, min_exposure=min_exposure, max_exposure=max_exposure, tau_bright=tau_bright,
                     tau_dark=tau_dark, device=device)
    return {'exposure': result.exposure.astype(exposure.dtype, copy=False), 'time': time}
