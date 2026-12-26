"""Cable shard layout as a tool on the declared cable advance of a Sim."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.wiring.test_cable_buoyancy import COUNT, attached


@pytest.mark.simulator
def test_shard_layout_tool():
    from tests.cable.core.test_cable_shard_layout import shards

    sim, _ = attached()
    whole, groups = {0: range(COUNT)}, {1: [4, 0, 2], 2: [6, 1, 3, 5]}
    layout = sim.tool('cable_shard_layout', before=shards(whole), after=shards(groups))
    expected = ops.locate('cable_shard_layout', 'host').cable_shard_layout(sim._model, shards(whole), shards(groups))
    assert layout.ports == expected.ports and layout.transfers == expected.transfers
    source = {spec.name: getattr(sim._data, spec.name).copy() for spec in layout.ports}
    outputs = {core: {name: np.zeros((len(ids), *value.shape[1:]), value.dtype) for name, value in source.items()}
               for core, ids in groups.items()}
    layout.copy_into({0: source}, outputs)
    layout.verify({0: source}, outputs)
    for core, ids in groups.items():
        for field in layout.fields:
            equal(field.view(outputs[core]), field.view(source)[list(ids)], err_msg=field.name)
