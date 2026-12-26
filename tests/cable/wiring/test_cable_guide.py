"""A point guide switched on as a cable term: the guide load on the path between the first and last node of the
cable reaches the external force of the bound frame."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.wiring.test_cable_end_buffer import loaded
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_sliding_mass import rows

GUIDE = dict(guides=((0, 0, -1),), guide_position=(1.5, 2, 1), guide_velocity=(0, 0, 0), target_length=3.0,
             stiffness=0.5, damping=0.125, target_rate=0)


@pytest.mark.simulator
def test_guide_term():
    sim, target, _ = heated(ops.Use('cable_guide', **GUIDE), state={})
    bound = sim._data.controls.copy()
    reference = ops.reference('cable_guide')
    force = np.zeros_like(target['position'])
    guide = np.float32(GUIDE['guide_position'])[None, None]
    for env, slots in rows(target):
        result = reference(target['position'][env, 0, slots][None], target['velocity'][env, 0, slots][None],
                           np.array([[0, len(slots) - 1]], np.int32), guide, np.zeros_like(guide),
                           np.zeros(1, np.int32), 1, GUIDE['target_length'], GUIDE['stiffness'], GUIDE['damping'],
                           GUIDE['target_rate'])
        force[env, 0, slots] = result.node_force[0]
    assert np.any(force != 0)
    loaded(sim, bound, force)
