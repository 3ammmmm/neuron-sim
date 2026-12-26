"""pbd_guide_ring as a term of the PBD step: chain 0-1-3 through a ring around node 2."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import advanced, attached, compare, rows, start

CONSTANTS = dict(radius=rows([1]), weights=rows([[1]]), chains=np.array([[0, 1, 3]]), guides=np.array([[2]]),
                 constraint_valid=rows([True], bool), iterations=2)
CARRIED = dict(ring_cursor=rows([1], np.int32), ring_normal=rows([[0, 1, 0]]))


def test_guide_ring_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_guide_ring', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_guide_ring')(**start(state), **CONSTANTS, initial_segment=CARRIED['ring_cursor'],
                                             normal=CARRIED['ring_normal'])
    compare(sim, {'position': result.position, 'velocity': result.velocity, 'ring_cursor': result.cursor},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_guide_ring_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_guide_ring', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_guide_ring'), carried=CARRIED)
