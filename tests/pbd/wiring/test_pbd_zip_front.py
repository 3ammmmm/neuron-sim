"""pbd_zip_front as a term of the PBD step: a front at 0.75 closing two stitches between 0-1 and 2-3."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.core.test_pbd_step_state import scene
from tests.pbd.wiring.test_pbd_axial_creep import NENV, advanced, attached, compare, rows, start

CONSTANTS = dict(reference_position=scene(NENV)['position'], curve_a=np.array([0, 1]), curve_b=np.array([2, 3]),
                 bounds=np.array([0, .5, 1]), compliance=rows([1e-3, 1e-3]), constraint_valid=rows([True, True], bool),
                 iterations=2, reverse=False)
CARRIED = dict(zip_endpoints=np.zeros((NENV, 2, 2, 2), np.int64), zip_weights=np.zeros((NENV, 2, 2, 2)),
               zip_closure=np.zeros((NENV, 2)), zip_multiplier=np.zeros((NENV, 2, 3)), zip_front=np.full(NENV, .75))


def test_zip_front_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_zip_front', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_zip_front')(**start(state), **CONSTANTS, front=CARRIED['zip_front'])
    history = result.history
    assert np.all(history.closure[0] > 0)
    compare(sim, {'position': result.position, 'velocity': result.velocity, 'zip_endpoints': history.endpoints,
                  'zip_weights': history.weights, 'zip_closure': history.closure,
                  'zip_multiplier': history.multiplier},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_zip_front_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_zip_front', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_zip_front'), carried=CARRIED)
