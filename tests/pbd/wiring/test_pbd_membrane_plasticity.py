"""pbd_membrane_plasticity as a term of the PBD step: triangle 0-1-2 flowing toward its stretched shape."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import advanced, attached, compare, rows, start

CONSTANTS = dict(material=rows([[[0, 0], [2, 0], [0, 1]]]), yield_limit=rows([[.0625] * 3]),
                 flow_rate=rows([[1] * 3]), compliance=rows([[1e-3] * 3]), triangles=np.array([[0, 1, 2]]),
                 constraint_valid=rows([True], bool), iterations=2, failure_limit=None)
CARRIED = dict(membrane_rest=rows([[1, 1, 0]]), membrane_dissipation=rows([0]), membrane_failed=rows([False], bool))


def test_membrane_plasticity_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_membrane_plasticity', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_membrane_plasticity')(**start(state), **CONSTANTS, rest=CARRIED['membrane_rest'],
                                                      dissipation=CARRIED['membrane_dissipation'],
                                                      failed=CARRIED['membrane_failed'])
    compare(sim, {'position': result.position, 'velocity': result.velocity, 'membrane_rest': result.rest,
                  'membrane_dissipation': result.dissipation, 'membrane_failed': result.failed},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_membrane_plasticity_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_membrane_plasticity', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_membrane_plasticity'), carried=CARRIED)
