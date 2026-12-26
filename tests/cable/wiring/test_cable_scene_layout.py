"""Cable scene layout as a tool, in the precision of the attached cable grid."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.core.test_cable_scene_layout import LINE
from tests.cable.wiring.test_cable_buoyancy import attached


@pytest.mark.simulator
def test_scene_layout_tool():
    sim, target = attached()
    loop = {'points': [(0, 0, 0), (1, 0, 0), (1, 1, 0)], 'area': 0.5, 'closed': True}
    layout = ops.locate('cable_scene_layout', 'host')
    got = sim.tool('cable_scene_layout', curves=[LINE, loop], connections=[((0, 0), (1, 0))], fixed=[(0, 2)])
    expected = layout.build_cable_scene_layout([LINE, layout.CableCurve(**loop)], [((0, 0), (1, 0))], [(0, 2)],
                                               dtype=target['position'].dtype)
    assert got.reference_position.dtype == np.float32
    for name in ('reference_position', 'edges', 'rest_length', 'area', 'fixed', 'branch_id', 'segment_id'):
        equal(getattr(got, name), getattr(expected, name), err_msg=name)
    for actual, want in zip(got.sample_node, expected.sample_node, strict=True):
        equal(actual, want)
