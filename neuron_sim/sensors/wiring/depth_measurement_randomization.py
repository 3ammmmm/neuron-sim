"""Binds the rendered depth images of the step to depth_measurement_randomization: a depth camera's measured image."""

import numpy as np

from neuron_sim import ops


def run(depth, device, *, bounds, noise_base, noise_slope, drop_probability, levels, noise_sample, drop_sample,
        valid=None):
    """Measure ``raster_depth`` ``(nenv, ncam, height, width)`` with dropout, noise, clipping and quantization.

    The images are those the render topic published in the last step; pixels without a hit (depth
    -1) come out as missing. ``bounds`` (near, far), ``noise_base``, ``noise_slope``,
    ``drop_probability`` and the integer ``levels`` are given per environment or once for all.
    ``noise_sample`` (standard normal) and ``drop_sample`` (uniform in [0, 1)) are drawn by the caller
    with the shape of the images, or broadcast to it. ``valid`` masks pixels (default all). Returns
    ``DepthMeasurement``; the published images are left as they are.
    """
    nenv, dtype = len(depth), depth.dtype
    bounds = np.ascontiguousarray(np.broadcast_to(np.asarray(bounds, dtype), (nenv, 2)))
    noise_base, noise_slope, drop_probability = (
        np.ascontiguousarray(np.broadcast_to(np.asarray(value, dtype), (nenv,)))
        for value in (noise_base, noise_slope, drop_probability))
    levels = np.ascontiguousarray(np.broadcast_to(np.asarray(levels), (nenv,)))
    valid = np.ones(depth.shape, bool) if valid is None else np.broadcast_to(np.asarray(valid), depth.shape)
    noise_sample, drop_sample = (np.ascontiguousarray(np.broadcast_to(np.asarray(sample, dtype), depth.shape))
                                 for sample in (noise_sample, drop_sample))
    return ops.run('depth_measurement_randomization', depth, valid, bounds, noise_base, noise_slope,
                   drop_probability, levels, noise_sample, drop_sample, device=device)
