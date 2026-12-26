"""fem_shard_layout as a tool: the shard partition of the attached FEM batch."""

from neuron_sim import fem
from neuron_sim.fem.core import fem_shard_layout
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


def test_fem_shard_layout_tool():
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data))
    desc = sim.tool('fem_shard_layout', groups=[[6, 1], [3, 5, 0, 2, 4]])
    assert desc == fem_shard_layout.build(sim._model, sim._data, [[6, 1], [3, 5, 0, 2, 4]])
    assert desc.node_ids == tuple(mesh.node_id) and desc.element_ids == tuple(mesh.element_id)
    desc.check(sim._model, sim._data, [[6, 1], [3, 5, 0, 2, 4]])
    assert sim.tool('fem_shard_layout', groups=2) == fem_shard_layout.build(sim._model, sim._data, 2)
