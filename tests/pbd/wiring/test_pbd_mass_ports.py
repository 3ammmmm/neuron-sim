"""pbd_mass_ports as a term of the PBD step, against the operator on the continued step.

The system is every node of the scene, node 0 its lock. Mass enters at node 1 and leaves at node 3;
the new stocks become the step state's inverse masses.
"""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import advanced, attached, compare, rows, start

CONSTANTS = dict(nodes=np.array([0, 1, 2, 3]), endpoints=np.array([[1, 2], [2, 3]]), rest_length=np.array([1., 2.]),
                 compliance=np.array([.01, 0.]), constraint_valid=rows([True, True], bool),
                 node=rows([1, 3], np.int64), minimum_mass=.1, iterations=2)
CARRIED = dict(port_mass=rows([5, 1, 2, 1]), port_multiplier=rows([0, 0]),
               port_history_valid=rows([False, False], bool), port_timestep=rows(0.), port_request=rows([.5, -.25]),
               port_inflow_velocity=rows([[1, 0, 0], [0, 0, 0]]))


def test_mass_ports_continue_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_mass_ports', **CONSTANTS), carried=CARRIED)
    sim.step()
    inputs = start(state)
    position = inputs['position']
    binding = ops.reference('pbd_batch_state', 'Binding')(
        np.arange(4), position[0], np.zeros_like(position[0]), np.array([0., 1, 1, 1]), np.arange(2),
        CONSTANTS['endpoints'], CONSTANTS['rest_length'], CONSTANTS['compliance'])
    batch = ops.reference('pbd_batch_state', 'BatchState')(
        binding, position, inputs['velocity'], CARRIED['port_multiplier'], CARRIED['port_history_valid'],
        CARRIED['port_timestep'])
    result = ops.reference('pbd_mass_ports')(
        batch, CARRIED['port_mass'], inputs['timestep'], inputs['acceleration'], 2, CONSTANTS['node'],
        CARRIED['port_request'], CARRIED['port_inflow_velocity'], minimum_mass=CONSTANTS['minimum_mass'],
        constraint_valid=CONSTANTS['constraint_valid'])
    compare(sim, {'position': result.state.position, 'velocity': result.state.velocity, 'inv_mass': result.inv_mass,
                  'port_mass': result.mass, 'port_multiplier': result.state.multiplier,
                  'port_history_valid': result.state.history_valid, 'port_timestep': result.state.timestep},
            {'position': state['position'], 'velocity': state['velocity'], 'inv_mass': state['inv_mass'], **CARRIED})


def test_mass_ports_need_their_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_mass_ports', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_mass_ports'), carried=CARRIED)
