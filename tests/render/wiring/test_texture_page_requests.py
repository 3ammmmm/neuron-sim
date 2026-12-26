"""texture_page_requests as a tool: missing texture pages of the simulation's cameras, one queue per environment."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.render.texture.test_texture_page_requests import _frames
from tests.render.wiring.test_batch_camera import XML


def test_texture_page_requests_tool():
    sim = Sim(XML, nenv=1, device='reference')
    for pages, weights, visible, resident, capacity in _frames('rebind'):
        requests = sim.tool('texture_page_requests', pages=pages, weights=weights, visible=visible,
                            resident=resident, capacity=capacity)
        expected = ops.reference('texture_page_requests')(pages, weights, visible, resident, capacity)
        for actual, wanted in zip(requests, expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)
    pages, weights, visible, resident, capacity = next(_frames('rebind'))
    with pytest.raises(ValueError, match='nenv, ncam'):
        Sim(XML, nenv=2, device='reference').tool('texture_page_requests', pages=pages, weights=weights,
                                             visible=visible, resident=resident, capacity=capacity)
