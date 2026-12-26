"""relative_body_view as a query: ``sim.query`` against the operator on the stepped state of a free-floating prop."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_view_material_points import DEVICES, assert_same, body_motion, stepped


@pytest.mark.parametrize('device', DEVICES)
def test_relative_body_view_query(device):
    mjm, sim = stepped(device)
    reference_ids, target_ids = np.array([-1, 1, 5]), np.array([2, 3, 5, -1])
    result = sim.query('relative_body_view', reference_ids=reference_ids, target_ids=target_ids)
    state = sim.read('xpos', 'xquat')
    linvel, angvel = body_motion(sim, mjm, device)
    targets = np.broadcast_to(target_ids, (3, 4)).copy()
    expected = ops.run('relative_body_view', state['xpos'], state['xquat'], linvel, angvel, reference_ids,
                       targets, device=device)
    assert_same(result, expected)
    # valid is (nenv, S): the shared target row is broadcast to every environment.
    np.testing.assert_array_equal(result.valid, targets != -1)
    assert np.any(result.linvel != 0)
