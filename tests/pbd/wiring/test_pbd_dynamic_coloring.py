"""pbd_dynamic_coloring as the advance of a compliant plan without distance rows, over two steps."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import NENV, rows
from tests.pbd.wiring.test_pbd_colored_step import advanced, check, start
from tests.pbd.wiring.test_pbd_dynamic_topology import EDGES, HISTORY, RUNTIME, operator_edges, runtime

OUTPUTS = dict(edge_count=np.zeros(NENV, np.int64), edge_colors=rows([0, 0, 0], np.int64))


def test_dynamic_coloring_is_the_compliant_advance_over_two_steps():
    inputs = runtime()
    sim = advanced(RUNTIME, inputs, 'pbd_dynamic_coloring', dict(color_budget=2),
                   carried=dict(EDGES, **HISTORY, **OUTPUTS))
    nodes = start(inputs)
    previous = tuple(HISTORY.values())
    for valid in (EDGES['edge_valid'], rows([True, False, True], bool)):
        sim.solver('pbd').write(edge_valid=valid)
        sim.step()
        result = ops.reference('pbd_dynamic_coloring')(**nodes, **operator_edges(valid), color_budget=2,
                                                       previous=previous)
        check(sim, dict(position=result.position, velocity=result.velocity, edge_history_id=result.history.edge_id,
                        edge_history_multiplier=result.history.multiplier, edge_count=result.count,
                        edge_colors=result.colors),
              dict(position=inputs['position'], velocity=inputs['velocity'], **HISTORY))
        nodes = dict(nodes, position=result.position, velocity=result.velocity)
        previous = tuple(result.history)


def test_dynamic_coloring_needs_a_color_budget():
    with pytest.raises(ValueError, match='color_budget'):
        advanced(RUNTIME, runtime(), 'pbd_dynamic_coloring', {}, carried=dict(EDGES, **HISTORY))
