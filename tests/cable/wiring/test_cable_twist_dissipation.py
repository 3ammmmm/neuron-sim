"""Viscous twisting switched on as a cable term: the spins and node temperatures after a step match the
operator on the committed snapshot."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_heat import heated, temperatures
from tests.cable.wiring.test_cable_twist import added, spins, stepped

LOSS = dict(damping=0.25, inv_inertia=2.0, heat_capacity=0.5)


@pytest.mark.simulator
def test_twist_dissipation_term():
    initial = spins()
    sim, _, _ = heated(ops.Use('cable_twist_dissipation', **LOSS),
                       state={'cable_spin': initial, 'cable_node_temperature': temperatures()})
    state = added(sim, 'cable_material', 'cable_spin', 'cable_node_temperature')
    sim.step()
    snapshot = sim.solver('cable').read()
    reference = ops.reference('cable_twist_dissipation')

    def call(group, rows):
        local = np.zeros((*rows['cable_spin'].shape, 3), np.float32)
        local[..., 2] = rows['cable_spin']
        result = reference(group.nodes(snapshot['position']), group.edges, rows['cable_material'], local,
                           LOSS['damping'], LOSS['inv_inertia'], rows['cable_node_temperature'],
                           LOSS['heat_capacity'], cases.DT)
        return {'spin': result.next_omega[..., 2], 'temperature': result.next_temperature}

    want = stepped(snapshot, state, call, {'spin': 'cable_spin', 'temperature': 'cable_node_temperature'},
                   segment=('cable_material', 'cable_spin'))
    assert np.any(want['cable_node_temperature'] != state['cable_node_temperature'])
    got = added(sim, 'cable_spin', 'cable_node_temperature')
    close(got['cable_spin'], want['cable_spin'])
    close(got['cable_node_temperature'], want['cable_node_temperature'])
