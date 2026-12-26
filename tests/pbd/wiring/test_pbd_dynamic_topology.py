"""pbd_dynamic_topology as the advance of a compliant plan without distance rows: a runtime edge set.

Two steps; before the second one edge is removed and another added, and the kept edge starts from
the multiplier the first step carried.
"""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.pbd.core import pbd_step_state as ports
from tests.pbd.core.test_pbd_step_state import MIXED, scene
from tests.pbd.wiring.test_pbd_axial_creep import NENV, rows
from tests.pbd.wiring.test_pbd_colored_step import advanced, check, start

RUNTIME = ports.Plan(MIXED.node_id, mode='compliant', iterations=3)
EDGES = dict(edge_endpoints=rows([[0, 1], [1, 3], [1, 2]], np.int64), edge_id=rows([5, 7, 9], np.int64),
             edge_rest=rows([1, 1.5, 1]), edge_compliance=rows([.25, 0, .125]),
             edge_valid=rows([True, True, False], bool))
HISTORY = dict(edge_history_id=rows([-1, -1, -1], np.int64), edge_history_endpoints=rows([[-1, -1]] * 3, np.int64),
               edge_history_multiplier=rows([0, 0, 0]))
OUTPUTS = dict(edge_count=np.zeros(NENV, np.int64), edge_offsets=rows([0] * 5, np.int64),
               edge_incident=rows([0] * 6, np.int64))


def runtime():
    """The scene's nodes without constraint families."""
    inputs = scene(NENV)
    del inputs['timestep']
    inputs['families'] = {}
    return inputs


def operator_edges(valid):
    """The carried edge set with ``valid`` as the operator takes it."""
    return dict(rest_length=EDGES['edge_rest'], compliance=EDGES['edge_compliance'],
                endpoints=EDGES['edge_endpoints'], edge_id=EDGES['edge_id'], constraint_valid=valid, iterations=3)


def test_dynamic_topology_is_the_compliant_advance_over_two_steps():
    inputs = runtime()
    sim = advanced(RUNTIME, inputs, 'pbd_dynamic_topology', {}, carried=dict(EDGES, **HISTORY, **OUTPUTS))
    nodes = start(inputs)
    previous = tuple(HISTORY.values())
    for valid in (EDGES['edge_valid'], rows([True, False, True], bool)):
        sim.solver('pbd').write(edge_valid=valid)
        sim.step()
        result = ops.reference('pbd_dynamic_topology')(**nodes, **operator_edges(valid), previous=previous)
        check(sim, dict(position=result.position, velocity=result.velocity, edge_history_id=result.history.edge_id,
                        edge_history_endpoints=result.history.endpoints,
                        edge_history_multiplier=result.history.multiplier, edge_count=result.count,
                        edge_offsets=result.node_offsets, edge_incident=result.incident_edges),
              dict(position=inputs['position'], velocity=inputs['velocity'], **HISTORY))
        nodes = dict(nodes, position=result.position, velocity=result.velocity)
        previous = tuple(result.history)
    assert result.migrated[0, 0] != 0


def test_dynamic_topology_refuses_plan_distance_rows():
    inputs = scene(NENV)
    del inputs['timestep']
    inputs['families'] = {'distance': inputs['families']['distance']}
    plan = ports.Plan(MIXED.node_id, MIXED.distance, mode='compliant', iterations=3)
    with pytest.raises(ValueError, match='distance rows'):
        advanced(plan, inputs, 'pbd_dynamic_topology', {}, carried=dict(EDGES, **HISTORY))
