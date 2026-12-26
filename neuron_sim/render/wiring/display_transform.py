"""Display image of the frame after the step: camera exposure, Reinhard mapping, sRGB encoding and alpha."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame


def run(raster_rgb, raster_depth, raster_geomid, render_rgb, render_depth, render_geomid, stat, exposure, device):
    """(E,C,H,W,4) sRGB and alpha of the frame with the current ``render_exposure`` gains."""
    rgb, _, geomid = frame.base('display_transform', stat, (raster_rgb, raster_depth, raster_geomid),
                                (render_rgb, render_depth, render_geomid))
    result = ops.run('display_transform', rgb, exposure, geomid >= 0, device=device)
    return np.concatenate((result.encoded, result.alpha[..., None]), axis=-1).astype(rgb.dtype, copy=False)
