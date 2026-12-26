"""pbd_goal_motion as a term of the PBD step, against the operator on the continued step."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import NENV, advanced, attached, compare, rows, start

CONSTANTS = dict(reference=rows([[2, 3, 0]]), bindings=np.array([[3, 0]]), weights=np.ones((NENV, 1, 1)),
                 compliance=rows([[1e-3, 1e-3, 1e-3]]), constraint_valid=rows([True], bool), iterations=2,
                 substeps=1)
CARRIED = dict(goal_previous_pose=rows([[0, 0, 0, 1, 0, 0, 0]]), goal_current_pose=rows([[.25, 0, 0, 1, 0, 0, 0]]))


def test_goal_motion_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_goal_motion', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_goal_motion')(**start(state), **CONSTANTS,
                                              previous_pose=CARRIED['goal_previous_pose'],
                                              current_pose=CARRIED['goal_current_pose'])
    compare(sim, {'position': result.position, 'velocity': result.velocity,
                  'goal_previous_pose': CARRIED['goal_current_pose']},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_goal_motion_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_goal_motion', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_goal_motion'), carried=CARRIED)
