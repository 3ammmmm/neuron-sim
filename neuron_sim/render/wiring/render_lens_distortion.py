"""Brown-Conrady sampling maps and ideal rays for the cameras of the simulation."""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout_render import _hw


def run(sim, device, coefficients, enabled=True, inverse=True):
    """Return the ``LensMap`` of every camera of every environment, ``(nenv, ncam, height, width, ...)``.

    The intrinsics are those of the raster pinhole of each camera: square pixels from ``cam_fovy`` and the
    principal point at the image centre. ``coefficients`` (k1, k2, p1, p2, k3) and ``enabled`` broadcast
    over (nenv, ncam).
    """
    model = sim._model
    height, width = _hw(model)
    focal = height / (2 * np.tan(np.deg2rad(np.asarray(model.cam_fovy, np.float64)) / 2))
    camera = np.stack((focal, focal, np.full_like(focal, width / 2), np.full_like(focal, height / 2)), axis=-1)
    intrinsics = np.broadcast_to(camera, (sim._data.nenv, model.ncam, 4)).astype(sim._data.dtype)
    return ops.run('render_lens_distortion', intrinsics, coefficients, width, height, enabled, inverse=inverse,
                   device=device)
