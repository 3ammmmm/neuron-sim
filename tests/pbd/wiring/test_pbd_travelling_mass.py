"""pbd_travelling_mass as a term of the PBD step, against the operator on the continued step.

One load rides the polyline through nodes 0, 1 and 3; its shares add to the masses of the nodes it
sits between, and the new masses become the step state's inverse masses.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import inverse, masses
from tests.pbd.wiring.test_pbd_axial_creep import advanced, attached, compare, rows, start

CONSTANTS = dict(path=np.array([0, 1, 3]), endpoints=np.array([[1, 2]]), rest_length=rows([1.]),
                 constraint_valid=rows([True], bool), iterations=2)
CARRIED = dict(travel_mass=rows([0, 1, 2, 1]), travel_arc_length=rows([1.5]), travel_load_mass=rows([.5]),
               travel_load_valid=rows([True], bool), travel_history_nodes=rows([[0, 0]], np.int64),
               travel_history_shares=rows([[0, 0]]))


def test_travelling_mass_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_travelling_mass', **CONSTANTS), carried=CARRIED)
    sim.step()
    inputs = start(state)
    _, fixed = masses(inputs.pop('inv_mass'), state['valid'])
    history = ops.reference('pbd_travelling_mass', 'LoadHistory')(CARRIED['travel_history_nodes'],
                                                                 CARRIED['travel_history_shares'])
    result = ops.reference('pbd_travelling_mass')(
        **inputs, mass=CARRIED['travel_mass'], fixed=fixed, **CONSTANTS, arc_length=CARRIED['travel_arc_length'],
        load_mass=CARRIED['travel_load_mass'], load_valid=CARRIED['travel_load_valid'], history=history)
    weights = inverse(result.mass, state['valid'] & ~fixed & (result.mass > 0))
    compare(sim, {'position': result.position, 'velocity': result.velocity, 'inv_mass': weights,
                  'travel_mass': result.mass, 'travel_history_nodes': result.history.nodes,
                  'travel_history_shares': result.history.shares},
            {'position': state['position'], 'velocity': state['velocity'], 'inv_mass': state['inv_mass'], **CARRIED})
    nodes = sim.solver('pbd').read('inv_mass', 'valid', 'fixed', 'dynamic')
    assert_array_equal(nodes['fixed'], nodes['valid'] & (nodes['inv_mass'] == 0))
    assert_array_equal(nodes['dynamic'], nodes['valid'] & (nodes['inv_mass'] > 0))


def test_travelling_mass_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_travelling_mass', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_travelling_mass'), carried=CARRIED)
