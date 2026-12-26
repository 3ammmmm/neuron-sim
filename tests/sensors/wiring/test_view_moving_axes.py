"""view_moving_axes as a query: ``sim.query`` against the operator on the stepped state of a free-floating prop."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_view_material_points import DEVICES, assert_same, batch, model, stepped


@pytest.mark.parametrize('device', DEVICES)
def test_view_moving_axes_query(device):
    mjm, sim = stepped(device)
    local_axis = np.array([[1, 0, 0], [0, 0, 1]], np.float32)[None].repeat(3, axis=0)
    obs_body = np.array([[2, 5]] * 3)
    result = sim.query('view_moving_axes', ref_body=1, obs_body=obs_body, local_axis=local_axis)
    data = batch(sim, 'xpos', 'xquat', 'subtree_com', 'cvel')
    expected = ops.run('view_moving_axes', model(mjm), data, 1, obs_body, local_axis, device=device)
    assert_same(result, expected)
    assert result.valid.all()
    assert np.any(result.projection_rate != 0)
