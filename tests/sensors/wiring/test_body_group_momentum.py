"""body_group_momentum as a query: ``sim.query`` against the operator on the stepped state of a free-floating prop."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_view_material_points import DEVICES, assert_same, body_motion, stepped

# bodies: world, base, arm1, arm2, tail, free2
MEMBERSHIP = np.array([[0, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 1], [0, 1, 1, 1, 1, 1]], bool)


@pytest.mark.parametrize('device', DEVICES)
def test_body_group_momentum_query(device):
    mjm, sim = stepped(device)
    result = sim.query('body_group_momentum', membership=MEMBERSHIP)
    state = sim.read('xipos', 'ximat')
    linvel, angvel = body_motion(sim, mjm, device, mjm.body_ipos)
    inertia = np.zeros((mjm.nbody, 3, 3), np.float32)
    inertia[:, (0, 1, 2), (0, 1, 2)] = mjm.body_inertia
    expected = ops.run('body_group_momentum', mjm.body_mass.astype(np.float32), inertia, state['xipos'],
                       state['ximat'], linvel, angvel, MEMBERSHIP, device=device)
    assert_same(result, expected)
    assert result['valid'].all()
    given = sim.query('body_group_momentum', membership=MEMBERSHIP, linvel=linvel, angvel=angvel)
    assert_same(given, expected)
