"""pbd_material_anchor_path as a term of the PBD step, against the operator on the continued step."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import advanced, attached, compare, rows, start

CONSTANTS = dict(triangles=np.array([[0, 1, 2]]), faces=np.array([[0]]), key_time=rows([[0, 1]]),
                 key_weights=rows([[[[.5, .25, .25], [.25, .5, .25]]]]), rate=rows([1]),
                 compliance=rows([1e-3]), constraint_valid=rows([True], bool), iterations=2)
CARRIED = dict(anchor_path_time=rows([.5]), anchor_path_target=rows([[1, .5, 0]]),
               anchor_path_target_velocity=rows([[0, 0, 0]]))


def test_material_anchor_path_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_material_anchor_path', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_material_anchor_path')(
        **start(state), **CONSTANTS, time=CARRIED['anchor_path_time'], target=CARRIED['anchor_path_target'],
        target_velocity=CARRIED['anchor_path_target_velocity'])
    compare(sim, {'position': result.position, 'velocity': result.velocity},
            {'position': state['position'], 'velocity': state['velocity']})


def test_material_anchor_path_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_material_anchor_path', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_material_anchor_path'), carried=CARRIED)
