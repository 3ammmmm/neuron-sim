"""pbd_anchor_budget as a term of the PBD step, against the operator on the continued step."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import advanced, attached, compare, rows, start

CONSTANTS = dict(bindings=np.array([[1, 0], [3, 0]]), compliance=rows([1e-3, 1e-3]),
                 constraint_valid=rows([True, True], bool), capacity=rows([1]), recovery=rows([.5]))
CARRIED = dict(anchor_balance=rows([.5]), anchor_previous=rows([[2, 0, 0], [2, 3, 0]]),
               anchor_current=rows([[2.25, 0, 0], [2, 3.25, 0]]))


def test_anchor_budget_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_anchor_budget', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_anchor_budget')(**start(state), **CONSTANTS, balance=CARRIED['anchor_balance'],
                                                previous_anchor=CARRIED['anchor_previous'],
                                                current_anchor=CARRIED['anchor_current'])
    compare(sim, {'position': result.position, 'velocity': result.velocity, 'anchor_balance': result.balance,
                  'anchor_previous': CARRIED['anchor_current']},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_anchor_budget_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_anchor_budget', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_anchor_budget'), carried=CARRIED)
