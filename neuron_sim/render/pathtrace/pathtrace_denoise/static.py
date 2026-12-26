"""Bindings and constants of the path tracer's denoiser.

    ATROUS    filtered = one à-trous pass over colour, guided by albedo, normal and depth
    TEMPORAL  (blended, counted) = colour blended into the running mean of earlier frames

Images are ``(..., H, W, 3)`` float arrays (depth ``(..., H, W)``, ``-1`` where the camera ray hit nothing).
The filter taps follow the B3 spline: ``WEIGHTS[k]`` is the weight of offset ``k - 2`` along one axis, so a
5 x 5 tap has weight ``WEIGHTS[dy + 2] * WEIGHTS[dx + 2]`` before the edge-stopping terms. ``EPSILON`` keeps the
relative depth term and the albedo division finite.
"""

from neuron_sim.types import Binding

ATROUS = Binding('pathtrace_denoise', ('color', 'albedo', 'normal', 'depth'), ('filtered',))

TEMPORAL = Binding('pathtrace_temporal', ('color', 'history', 'count', 'accept'), ('blended', 'counted'))

WEIGHTS = (0.0625, 0.25, 0.375, 0.25, 0.0625)

EPSILON = 1e-3
