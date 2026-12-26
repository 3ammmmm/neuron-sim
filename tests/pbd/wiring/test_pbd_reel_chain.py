"""pbd_reel_chain as a term of the PBD step: a reel at node 0 paying out the chain 3-1-0."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import advanced, attached, compare, rows, start

CONSTANTS = dict(chains=np.array([[3, 1, 0]]), segment_length=np.array([[1., 1.]]), min_length=rows([.5]),
                 max_length=rows([2]), compliance=rows([0]), constraint_valid=rows([True], bool), iterations=2)
CARRIED = dict(reel_available_length=rows([1.5]), reel_speed=rows([.25]))


def test_reel_chain_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_reel_chain', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_reel_chain')(**start(state), **CONSTANTS,
                                             available_length=CARRIED['reel_available_length'],
                                             reel_speed=CARRIED['reel_speed'])
    compare(sim, {'position': result.position, 'velocity': result.velocity,
                  'reel_available_length': result.available_length},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_reel_chain_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_reel_chain', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_reel_chain'), carried=CARRIED)
