"""pbd_thermal_strain as a term of the PBD step, against the operator from the start of the step."""

import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import EDGES, advanced, attached, compare, rows

CONSTANTS = dict(original_length=rows([2, 3]), reference_temperature=rows([20, 20]), expansion=rows([1e-3, 2e-3]),
                 compliance=rows([1e-3, 0]), endpoints=EDGES, constraint_valid=rows([True, True], bool), iterations=2)
CARRIED = dict(plastic_rest_length=rows([2, 3]), thermal_temperature=rows([20, 80, 50, 120]))


def test_thermal_strain_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_thermal_strain', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_thermal_strain')(
        state['timestep'][0], state['original_position'], state['position'], state['inv_mass'],
        temperature=CARRIED['thermal_temperature'], rest_length=CARRIED['plastic_rest_length'],
        valid=state['valid'], **CONSTANTS)
    compare(sim, {'position': result.position, 'velocity': result.velocity,
                  'plastic_rest_length': CARRIED['plastic_rest_length']},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_thermal_strain_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_thermal_strain', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_thermal_strain'), carried=CARRIED)
