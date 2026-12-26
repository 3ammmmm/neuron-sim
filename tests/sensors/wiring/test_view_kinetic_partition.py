"""view_kinetic_partition as a query: ``sim.query`` against the operator on the stepped state of a free prop."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_view_material_points import DEVICES, assert_same, body_motion, stepped

# bodies: world, base, arm1, arm2, tail, free2
MEMBERSHIP = np.array([[0, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1]], bool)


@pytest.mark.parametrize('device', DEVICES)
def test_view_kinetic_partition_query(device):
    mjm, sim = stepped(device)
    result = sim.query('view_kinetic_partition', membership=MEMBERSHIP)
    state = sim.read('xipos', 'ximat')
    velocity, omega = body_motion(sim, mjm, device, mjm.body_ipos)
    axes = state['ximat']
    inertia = (axes * mjm.body_inertia.astype(np.float32)[None, :, None]) @ axes.swapaxes(-1, -2)
    dynamic = mjm.body_dofnum[mjm.body_weldid] != 0
    expected = ops.run('view_kinetic_partition', state['xipos'], velocity, omega, mjm.body_mass.astype(np.float32),
                       np.ascontiguousarray(inertia), np.broadcast_to(MEMBERSHIP, (3, 2, mjm.nbody)).copy(), dynamic,
                       device=device)
    assert_same(result, expected)
    assert np.all(result.total > 0)
