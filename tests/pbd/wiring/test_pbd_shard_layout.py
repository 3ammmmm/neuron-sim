"""pbd_shard_layout as a tool: the rows of the attached mixed scene over two cores, one environment each."""

import pytest

from neuron_sim.pbd.core import pbd_shard_layout
from tests.pbd.wiring.test_pbd_curve_length import ENABLED, term_sim

GROUPS = [[1], [0]]


def test_pbd_shard_layout_tool():
    sim = term_sim(())
    actual = sim.tool('pbd_shard_layout', groups=GROUPS)
    expected = pbd_shard_layout.build(sim._model, sim._data, GROUPS)
    assert actual.topology == expected.topology
    assert (actual.inputs, actual.outputs) == (expected.inputs, expected.outputs)
    assert actual.enabled == expected.enabled == tuple(ENABLED.tolist())
    assert actual.placement.locations == expected.placement.locations == ((1, 0), (0, 0))
    assert actual.rows() == expected.rows()
    assert actual.rows()[0].outputs == actual.outputs and actual.rows()[1].old_outputs == actual.outputs


def test_pbd_shard_layout_is_not_a_term():
    with pytest.raises(ValueError, match='sim.tool'):
        term_sim(('pbd_shard_layout',))
