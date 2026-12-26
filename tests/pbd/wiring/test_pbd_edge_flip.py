"""pbd_edge_flip as a term of a plan without constraint rows, against the operator on the continued step.

The two triangles 0-1-2 and 1-3-2 share the edge 1-2; the request flips it to 0-3, and the
surface edges then pull the nodes toward the lengths of the material coordinates.
"""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import compare, rows
from tests.pbd.wiring.test_pbd_axial_creep import start as continued
from tests.pbd.wiring.test_pbd_colored_step import advanced
from tests.pbd.wiring.test_pbd_dynamic_topology import RUNTIME, runtime

CONSTANTS = dict(material=1.1 * runtime()['position'], compliance=.01, face_valid=rows([True, True], bool))
CARRIED = dict(flip_triangles=rows([[0, 1, 2], [1, 3, 2]], np.int64), flip_requests=rows([[1, 2]], np.int64),
               flip_history_id=rows([-1] * 6, np.int64), flip_history_endpoints=rows([[-1, -1]] * 6, np.int64),
               flip_history_multiplier=rows([0] * 6))


def test_edge_flip_continues_the_step():
    plain = advanced(RUNTIME, runtime(), None, None)
    plain.step()
    state = plain.solver('pbd').read()
    sim = advanced(RUNTIME, runtime(), None, None, carried=CARRIED, terms=(ops.Use('pbd_edge_flip', **CONSTANTS),))
    sim.step()
    inputs = continued(state)
    previous = ops.reference('pbd_dynamic_topology', 'EdgeHistory')(
        CARRIED['flip_history_id'], CARRIED['flip_history_endpoints'], CARRIED['flip_history_multiplier'])
    result = ops.reference('pbd_edge_flip')(**inputs, **CONSTANTS, triangles=CARRIED['flip_triangles'],
                                            requests=CARRIED['flip_requests'], previous=previous)
    assert result.accepted.all()
    history = result.step.history
    compare(sim, {'position': result.step.position, 'velocity': result.step.velocity,
                  'flip_triangles': result.triangles, 'flip_requests': np.full_like(CARRIED['flip_requests'], -1),
                  'flip_history_id': history.edge_id, 'flip_history_endpoints': history.endpoints,
                  'flip_history_multiplier': history.multiplier},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_edge_flip_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        advanced(RUNTIME, runtime(), None, None, terms=(ops.Use('pbd_edge_flip', **CONSTANTS),))
    with pytest.raises(ValueError, match='constants'):
        advanced(RUNTIME, runtime(), None, None, carried=CARRIED, terms=('pbd_edge_flip',))
