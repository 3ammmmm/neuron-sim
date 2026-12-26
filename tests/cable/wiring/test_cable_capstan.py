"""A capstan wrap switched on as a cable term: before the step the wrap between the first and last node of the
cable advances its rest lengths and slip, and its side tensions reach the external force of the bound frame."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.wiring.test_cable_buoyancy import COUNT, close
from tests.cable.wiring.test_cable_end_buffer import loaded
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_sliding_mass import rows
from tests.cable.wiring.test_cable_twist import added

WRAP = dict(wraps=((0, 0, -1),), center=(1.5, 3, 0.5), axis=(0, 0, 1), radius=0.25, winding=1, friction=0.3,
            stiffness=(2, 2))


@pytest.mark.simulator
def test_capstan_term():
    rest = np.broadcast_to(np.float32([3.0, 1.5]), (COUNT, 1, 2)).copy()
    sim, target, _ = heated(ops.Use('cable_capstan', **WRAP), state={'cable_wrap_rest_length': rest})
    bound = sim._data.controls.copy()
    state = added(sim, 'cable_wrap_rest_length', 'cable_wrap_slip')
    reference = ops.reference('cable_capstan')
    want = {name: np.array(value, copy=True) for name, value in state.items()}
    force = np.zeros_like(target['position'])
    center = np.asarray(WRAP['center'], np.float32)
    for env, slots in rows(target):
        pair = slots[[0, -1]]
        nodes = target['position'][env, 0, pair]
        direction = np.stack((center - nodes[0], nodes[1] - center))
        result = reference(direction[None], WRAP['axis'], WRAP['radius'], WRAP['winding'], WRAP['friction'],
                           np.linalg.norm(direction, axis=-1)[None], state['cable_wrap_rest_length'][env, 0][None],
                           WRAP['stiffness'], state['cable_wrap_slip'][env, 0][None])
        want['cable_wrap_rest_length'][env, 0] = result.rest_length[0]
        want['cable_wrap_slip'][env, 0] = result.slip[0]
        force[env, 0, pair] += result.force[0]
    assert np.any(force != 0)
    loaded(sim, bound, force)
    got = added(sim, *want)
    for name, value in want.items():
        close(got[name], value)
