"""pbd_distance_plastic as a term of the PBD step, against the operator from the start of the step."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.pbd.wiring import pbd_distance_plastic
from tests.pbd.wiring.test_pbd_axial_creep import EDGES, ENABLED, advanced, attached, compare, rows
from tests.pbd.wiring.test_pbd_shape_matching import device_state

CONSTANTS = dict(original_length=rows([2, 3]), compression=rows([.05, .05]), stretch=rows([.05, .05]),
                 flow_rate=rows([.5, .5]), min_ratio=rows([.5, .5]), max_ratio=rows([1.5, 1.5]),
                 compliance=rows([1e-3, 0]), endpoints=EDGES, constraint_valid=rows([True, True], bool), iterations=2)
CARRIED = dict(plastic_rest_length=rows([1.6, 3.4]))


def test_distance_plastic_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_distance_plastic', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_distance_plastic')(
        state['timestep'][0], state['original_position'], state['position'], state['inv_mass'],
        rest_length=CARRIED['plastic_rest_length'], valid=state['valid'], **CONSTANTS)
    compare(sim, {'position': result.position, 'velocity': result.velocity,
                  'plastic_rest_length': result.rest_length},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_distance_plastic_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_distance_plastic', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_distance_plastic'), carried=CARRIED)


@pytest.mark.simulator
def test_distance_plastic_ports():
    """The glue on the simulator (kernel launched port by port) agrees with the glue on the reference, in float32."""
    state = device_state()
    constants = {name: value.astype(np.float32) if value.dtype.kind == 'f' else value
                 for name, value in CONSTANTS.items() if isinstance(value, np.ndarray)}
    constants['iterations'] = CONSTANTS['iterations']
    rest_length = CARRIED['plastic_rest_length'].astype(np.float32)
    expected = pbd_distance_plastic.entry(**state, rest_length=rest_length, device='reference', **constants)
    actual = pbd_distance_plastic.entry(**state, rest_length=rest_length, device='sim', **constants)
    for field in ('position', 'velocity', 'rest_length'):
        value, target = actual[field], expected[field]
        assert value.dtype == target.dtype == np.float32
        assert np.all(np.abs(value - target) <= 2.**-19 * (1 + np.abs(target))), field
    assert_array_equal(actual['position'][~ENABLED], state['position'][~ENABLED])
    assert_array_equal(actual['rest_length'][~ENABLED], rest_length[~ENABLED])
