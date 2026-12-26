"""depth_measurement_randomization as a tool: a depth camera's measurement of the depth images of the step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sensors.wiring.test_depth_point_view import camera_sim, same


def test_depth_measurement_randomization_measures_the_published_depth():
    """Shared parameters are broadcast per environment; misses come out missing; the images are not changed."""
    _, sim = camera_sim()
    depth = sim.read('raster_depth')['raster_depth']
    rng = np.random.default_rng(41)
    noise = rng.standard_normal(depth.shape).astype(depth.dtype)
    drop = rng.random(depth.shape, dtype=depth.dtype)
    result = sim.tool('depth_measurement_randomization', bounds=(.5, 6.), noise_base=.01, noise_slope=.002,
                      drop_probability=.1, levels=1024, noise_sample=noise, drop_sample=drop)
    nenv = len(depth)
    expected = ops.reference('depth_measurement_randomization')(
        depth, np.ones(depth.shape, bool), np.tile(np.array([.5, 6.], depth.dtype), (nenv, 1)),
        np.full(nenv, .01, depth.dtype), np.full(nenv, .002, depth.dtype), np.full(nenv, .1, depth.dtype),
        np.full(nenv, 1024), noise, drop)
    same(result, expected)
    assert_array_equal(result.invalid, depth <= 0)
    assert_array_equal(result.depth[depth <= 0], -1)
    assert result.valid.any()
    assert_array_equal(sim.read('raster_depth')['raster_depth'], depth)
