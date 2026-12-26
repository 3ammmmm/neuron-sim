"""A moving distributed mass switched on as a cable term: before the step the attachment table moves, the node
masses of the bound frame include the attached mass and the momentum it brings reaches the external force."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close
from tests.cable.wiring.test_cable_end_buffer import loaded
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_sliding_mass import rows
from tests.cable.wiring.test_cable_twist import added

ATTACHED = dict(rate=(0.25, 0.25, 0, 0), velocity_in=(0, 0, 0.5), velocity_out=(0, 0, 0))


@pytest.mark.simulator
def test_distributed_mass_term():
    table = np.broadcast_to(np.float32([0.5, 2.5, 0.25, 0.5]), (COUNT, 1, 4)).copy()
    sim, target, _ = heated(ops.Use('cable_distributed_mass', **ATTACHED), state={'cable_attachment': table})
    bound = sim._data.controls.copy()
    current = table + cases.DT * np.float32(ATTACHED['rate'])
    reference = ops.reference('cable_distributed_mass')
    force = np.zeros_like(target['position'])
    mass = np.zeros(target['position'].shape[:-1], np.float32)
    for env, slots in rows(target, material=True):
        weight = bound[env, 0, slots, 0]
        fixed = target['fixed'][env, 0, slots] | (weight <= 0)
        velocity = target['velocity'][env, 0, slots]
        result = reference(target['arc'][env, 0, slots][None], np.where(weight > 0, 1 / weight, 0)[None],
                           velocity[None], table[env][None], current[env][None], ATTACHED['velocity_in'],
                           ATTACHED['velocity_out'], fixed[None])
        free = ~fixed & (result.node_mass[0] > 0)
        change = (result.velocity[0] - velocity) * (result.node_mass[0] / cases.DT)[:, None]
        force[env, 0, slots] = np.where(free[:, None], change, 0)
        mass[env, 0, slots] = np.where(free, result.node_mass[0], 0)
    assert np.any(force != 0)
    loaded(sim, bound, force, mass)
    close(added(sim, 'cable_attachment')['cable_attachment'], current)
