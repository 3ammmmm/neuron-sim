"""pbd_axial_relaxation as a term of the PBD step, against the operator on the continued step."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import EDGES, advanced, attached, compare, rows, start

CONSTANTS = dict(rest_length=rows([1.8, 3.2]), equilibrium_stiffness=rows([10, 5]),
                 branch_stiffness=rows([[4, 2], [4, 2]]), relaxation_time=rows([[1, 3], [1, 3]]), endpoints=EDGES,
                 constraint_valid=rows([True, True], bool), iterations=2)
CARRIED = dict(relaxation_history=rows(np.zeros((2, 2))))


def test_axial_relaxation_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_axial_relaxation', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_axial_relaxation')(**start(state), **CONSTANTS,
                                                   history=CARRIED['relaxation_history'])
    compare(sim, {'position': result.position, 'velocity': result.velocity, 'relaxation_history': result.history},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_axial_relaxation_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_axial_relaxation', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_axial_relaxation'), carried=CARRIED)
