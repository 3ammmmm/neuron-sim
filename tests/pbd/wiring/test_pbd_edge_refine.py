"""pbd_edge_refine as a term of a plan without constraint rows, against the operator on the continued step.

The runtime edge 1-2 is split at its middle; node 3, invalid at the start, is the free slot the
split brings in, with a quarter of each endpoint's mass.
"""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import compare, rows
from tests.pbd.wiring.test_pbd_axial_creep import start as continued
from tests.pbd.wiring.test_pbd_colored_step import advanced
from tests.pbd.wiring.test_pbd_dynamic_topology import RUNTIME, runtime

EDGES = dict(edge_endpoints=rows([[1, 2], [0, 0]], np.int64), edge_id=rows([4, -1], np.int64),
             edge_rest=rows([2, 0]), edge_compliance=rows([.1, 0]), edge_valid=rows([True, False], bool))
HISTORY = dict(edge_history_id=rows([-1, -1], np.int64), edge_history_endpoints=rows([[-1, -1]] * 2, np.int64),
               edge_history_multiplier=rows([0, 0]))
REQUESTS = dict(refine_parent=rows([0], np.int64), refine_ratio=rows([.5]), refine_share=rows([[.25, .25]]),
                refine_child_id=rows([[10, 11]], np.int64), refine_enabled=rows([True], bool))
CARRIED = dict(EDGES, **HISTORY, **REQUESTS)


def spare():
    """The scene's nodes without constraint rows; node 3 is a free slot."""
    inputs = runtime()
    inputs['valid'][:, 3] = False
    return inputs


def test_edge_refine_continues_the_step():
    plain = advanced(RUNTIME, spare(), None, None)
    plain.step()
    state = plain.solver('pbd').read()
    sim = advanced(RUNTIME, spare(), None, None, carried=CARRIED, terms=('pbd_edge_refine',))
    sim.step()
    inputs = continued(state)
    chain = ops.reference('pbd_edge_refine', 'Chain')(
        inputs['position'], inputs['velocity'], inputs['acceleration'], inputs['inv_mass'], inputs['valid'],
        EDGES['edge_endpoints'], EDGES['edge_id'], EDGES['edge_rest'], EDGES['edge_compliance'],
        EDGES['edge_valid'])
    requests = ops.reference('pbd_edge_refine', 'Refinement')(*REQUESTS.values())
    previous = ops.reference('pbd_dynamic_topology', 'EdgeHistory')(*HISTORY.values())
    result = ops.reference('pbd_edge_refine')(inputs['timestep'], chain, requests, previous=previous)
    assert result.committed.all()
    refined, history = result.refined, result.history
    compare(sim, {'position': result.state.position, 'velocity': result.state.velocity,
                  'inv_mass': refined.inv_mass, 'valid': refined.valid,
                  'fixed': refined.valid & (refined.inv_mass == 0), 'dynamic': refined.valid & (refined.inv_mass > 0),
                  'edge_endpoints': refined.endpoints, 'edge_id': refined.edge_id, 'edge_rest': refined.rest_length,
                  'edge_compliance': refined.compliance, 'edge_valid': refined.constraint_valid,
                  'edge_history_id': history.edge_id, 'edge_history_endpoints': history.endpoints,
                  'edge_history_multiplier': history.multiplier,
                  'refine_enabled': np.zeros_like(REQUESTS['refine_enabled'])},
            {'position': state['position'], 'velocity': state['velocity'], 'inv_mass': state['inv_mass'],
             'valid': state['valid'], 'fixed': state['fixed'], 'dynamic': state['dynamic'], **CARRIED})


def test_edge_refine_needs_its_carried_fields_and_takes_no_constants():
    with pytest.raises(ValueError, match='carried fields missing'):
        advanced(RUNTIME, spare(), None, None, terms=('pbd_edge_refine',))
    with pytest.raises(ValueError, match='constants'):
        advanced(RUNTIME, spare(), None, None, carried=CARRIED, terms=(ops.Use('pbd_edge_refine', iterations=1),))
