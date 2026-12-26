"""Camera-ordered closed axial depth intervals, in world units."""

import numpy as np


def make_raster_clip(model, intervals=None, dtype=None):
    """Snapshot MjModel visual.map or explicit (ncam, 2) world distances.

    A loaded Model has no visual.map, so pass explicit intervals for it.
    The returned table has no environment axis and does not alias the input.
    """
    dtype = np.dtype(dtype if dtype is not None else getattr(model, 'dtype', np.float64))
    if dtype not in (np.float32, np.float64):
        raise TypeError('raster clip requires float32 or float64')
    shape = (model.ncam, 2)
    if intervals is None:
        if not hasattr(model, 'vis'):
            raise ValueError('provide intervals or a source model with visual.map')
        mapping = model.vis.map
        bounds = np.array([mapping.znear, mapping.zfar]) * model.stat.extent
        intervals = np.broadcast_to(bounds, shape)
    clip = np.array(intervals, dtype=dtype, copy=True)
    if clip.shape != shape or not np.isfinite(clip).all() or np.any(clip[:, 0] < 0) or np.any(clip[:, 0] > clip[:, 1]):
        raise ValueError('expected finite (ncam, 2) intervals with 0 <= near <= far')
    clip.setflags(write=False)
    return clip
