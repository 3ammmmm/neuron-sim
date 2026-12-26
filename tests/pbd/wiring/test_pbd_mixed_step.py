"""pbd_mixed_step as the advance of a mixed plan with distance and bending rows and a volume family."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.pbd.core import pbd_step_state as ports
from tests.pbd.core.test_pbd_step_state import MIXED
from tests.pbd.wiring.test_pbd_axial_creep import rows
from tests.pbd.wiring.test_pbd_colored_step import RIGID, advanced, check, rigid, start

BEND = ports.Plan(MIXED.node_id, MIXED.distance, angle=MIXED.angle, schedule=((('distance', 'angle'),),))
VOLUME = dict(volume_endpoints=np.array([[0, 1, 2, 3]]), rest_volume=rows([.25]), strength=rows([1.]),
              volume_valid=rows([True], bool))
INPUTS = dict(VOLUME, iterations=2)


def test_mixed_step_is_the_mixed_advance():
    inputs = rigid('distance', 'angle')
    sim = advanced(BEND, inputs, 'pbd_mixed_step', INPUTS)
    sim.step()
    distance, angle = inputs['families']['distance'], inputs['families']['angle']
    result = ops.reference('pbd_mixed_step')(
        **start(inputs), distance_endpoints=BEND.endpoints('distance'), rest_length=distance[1],
        distance_valid=distance[3], **VOLUME, angle_endpoints=BEND.endpoints('angle'), rest_cosine=angle[1],
        angle_valid=angle[3], iterations=2)
    check(sim, dict(position=result.position, velocity=result.velocity, predicted_position=result.predicted_position),
          dict(position=inputs['position'], velocity=inputs['velocity']))
    assert not sim.solver('pbd').read('distance_multiplier')['distance_multiplier'].any()


def test_mixed_step_refuses_area_rows_and_missing_volume():
    with pytest.raises(ValueError, match='area'):
        advanced(RIGID, rigid(), 'pbd_mixed_step', INPUTS)
    with pytest.raises(ValueError, match='rest_volume'):
        advanced(BEND, rigid('distance', 'angle'), 'pbd_mixed_step', dict(iterations=2))


def test_mixed_step_holds_the_row_of_a_nan_node():
    """A NaN node joined to the fixed node 0 by every family: the step commits, the anchor keeps its
    place and the NaN reaches no other node (every row of that environment touches it)."""
    inputs = rigid('distance', 'angle')
    inputs['position'] = inputs['position'].copy()
    inputs['position'][0, 1] = np.nan
    sim = advanced(BEND, inputs, 'pbd_mixed_step', INPUTS)
    sim.step()
    distance, angle = inputs['families']['distance'], inputs['families']['angle']
    result = ops.reference('pbd_mixed_step')(
        **start(inputs), distance_endpoints=BEND.endpoints('distance'), rest_length=distance[1],
        distance_valid=distance[3], **VOLUME, angle_endpoints=BEND.endpoints('angle'), rest_cosine=angle[1],
        angle_valid=angle[3], iterations=2)
    check(sim, dict(position=result.position, velocity=result.velocity, predicted_position=result.predicted_position),
          dict(position=inputs['position'], velocity=inputs['velocity']))
    position = sim.solver('pbd').read('position')['position']
    assert_array_equal(position[0, 0], inputs['position'][0, 0])
    assert np.isnan(position[0, 1]).all()
    assert np.isfinite(position[0, 2:]).all()


def test_mixed_step_refuses_a_nonfinite_volume_parameter():
    for name in ('rest_volume', 'strength'):
        with pytest.raises(ValueError, match='finite rest_volume and strength'):
            advanced(BEND, rigid('distance', 'angle'), 'pbd_mixed_step', dict(INPUTS, **{name: rows([np.nan])})).step()
