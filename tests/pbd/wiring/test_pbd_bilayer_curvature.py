"""pbd_bilayer_curvature as a term of the PBD step, against the operator from the start of the step."""

import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import HINGES, advanced, attached, compare, rows

CONSTANTS = dict(reference_temperature=rows([[20, 20]]), expansion=rows([[1e-3, 3e-3]]), thickness=rows([.1]),
                 dual_length=rows([1]), compliance=rows([1e-3]), hinges=HINGES, constraint_valid=rows([True], bool),
                 iterations=2)
CARRIED = dict(bilayer_rest_angle=rows([0]), bilayer_temperature=rows([[20, 60]]))


def test_bilayer_curvature_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_bilayer_curvature', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_bilayer_curvature')(
        state['timestep'][0], state['original_position'], state['position'], state['inv_mass'],
        temperature=CARRIED['bilayer_temperature'], rest_angle=CARRIED['bilayer_rest_angle'],
        valid=state['valid'], **CONSTANTS)
    compare(sim, {'position': result.position, 'velocity': result.velocity, **CARRIED},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_bilayer_curvature_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_bilayer_curvature', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_bilayer_curvature'), carried=CARRIED)
