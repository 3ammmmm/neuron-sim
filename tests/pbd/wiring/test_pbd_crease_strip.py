"""pbd_crease_strip as a term of the PBD step, against the operator on the continued step."""

import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import ENABLED, HINGES, advanced, attached, compare, rows, start

CONSTANTS = dict(width=rows([1]), target_turn=rows(.4), compliance=rows(1e-3), hinges=HINGES,
                 constraint_valid=rows([True], bool), iterations=2)
CARRIED = dict(crease_angle=rows([0]), crease_angle_valid=rows(False, bool))


def test_crease_strip_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_crease_strip', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_crease_strip')(**start(state), **CONSTANTS, previous_angle=None)
    compare(sim, {'position': result.position, 'velocity': result.velocity, 'crease_angle': result.angle,
                  'crease_angle_valid': ENABLED.copy()},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_crease_strip_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_crease_strip', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_crease_strip'), carried=CARRIED)
