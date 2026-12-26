"""relative_observation as a query: ``sim.query`` against the operator on the stepped state of a free-floating prop."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_view_material_points import DEVICES, assert_same, body_motion, stepped


@pytest.mark.parametrize('device', DEVICES)
def test_relative_observation_query(device):
    mjm, sim = stepped(device)
    ref_id, reset_ids = np.array([-1, 1, 5]), np.array([1])
    result = sim.query('relative_observation', ref_id=ref_id, body_id=2, reset_ids=reset_ids)
    state = sim.read('xpos', 'xquat')
    linvel, angvel = body_motion(sim, mjm, device)
    expected = ops.run('relative_observation', state['xpos'], state['xquat'], linvel, angvel, ref_id,
                       np.full(3, 2), reset_ids=reset_ids, device=device)
    assert_same(result, expected)
    np.testing.assert_array_equal(result.valid, [True, False, True])
    assert np.any(result.obs[0, 7:] != 0)
