"""pbd_mass_transfer as a term of the PBD step, against the operator on the continued step.

Node 1 pumps material into node 2 and node 3 into node 1; the new masses become the step state's
inverse masses.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import inverse
from tests.pbd.wiring.test_pbd_axial_creep import advanced, attached, compare, rows, start

FIXED = rows([True, False, False, False], bool)
CONSTANTS = dict(fixed=FIXED, transfers=np.array([[1, 2], [3, 1]]), request_valid=rows([True, True], bool),
                 endpoints=np.array([[1, 2]]), rest_length=rows([1.]), compliance=rows([.01]),
                 constraint_valid=rows([True], bool), iterations=2)
CARRIED = dict(transfer_mass=rows([5, 1, 2, 1]), transfer_requested=rows([.25, .5]),
               transfer_history_inv_mass=rows([0, 1, .5, 1]), transfer_history_valid=rows([False], bool),
               transfer_history_multiplier=rows([0.]))


def test_mass_transfer_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_mass_transfer', **CONSTANTS), carried=CARRIED)
    sim.step()
    inputs = start(state)
    del inputs['inv_mass']
    constants = {name: value for name, value in CONSTANTS.items() if name != 'fixed'}
    history = ops.reference('pbd_mass_transfer', 'TransferHistory')(
        inputs['timestep'], CONSTANTS['endpoints'], CONSTANTS['rest_length'], CONSTANTS['compliance'],
        CARRIED['transfer_history_inv_mass'], CARRIED['transfer_history_valid'],
        CARRIED['transfer_history_multiplier'])
    result = ops.reference('pbd_mass_transfer')(**inputs, mass=CARRIED['transfer_mass'], fixed=FIXED, **constants,
                                                requested=CARRIED['transfer_requested'], history=history)
    weights = inverse(result.mass, state['valid'] & ~FIXED & (result.mass > 0))
    compare(sim, {'position': result.position, 'velocity': result.velocity, 'inv_mass': weights,
                  'transfer_mass': result.mass, 'transfer_history_valid': result.history.valid,
                  'transfer_history_multiplier': result.history.multiplier},
            {'position': state['position'], 'velocity': state['velocity'], 'inv_mass': state['inv_mass'], **CARRIED})
    nodes = sim.solver('pbd').read('inv_mass', 'valid', 'fixed', 'dynamic')
    assert_array_equal(nodes['fixed'], nodes['valid'] & (nodes['inv_mass'] == 0))
    assert_array_equal(nodes['dynamic'], nodes['valid'] & (nodes['inv_mass'] > 0))


def test_mass_transfer_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_mass_transfer', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_mass_transfer'), carried=CARRIED)
