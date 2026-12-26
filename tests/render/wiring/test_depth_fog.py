"""Depth fog switched on as a render term: the fogged frame is render state after every step."""

import numpy as np
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.wiring import frame
from tests.render.wiring.test_camera_distortion import FOG, attached, published, state


def test_depth_fog_term():
    sim = attached(ops.Use('depth_fog', **FOG))
    rays = frame.rays(sim._model.cast(np.float32))
    assert np.all(rays[..., 2] == -1)
    for _ in range(2):
        sim.step()
        images = published(sim)
        expected = ops.reference('depth_fog')(images['cam_xpos'], images['cam_xmat'], rays, images['raster_depth'],
                                              images['raster_geomid'], images['raster_rgb'], **FOG)
        actual = state(sim, 'render_rgb', 'render_depth', 'render_geomid')
        assert np.any(expected.transmittance < 1)
        equal(actual['render_rgb'], expected.linear_rgb)
        equal(actual['render_depth'], images['raster_depth'])
        equal(actual['render_geomid'], images['raster_geomid'])
