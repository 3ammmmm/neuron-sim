"""render_extension_shard_layout as a tool: element addresses of the simulation's render launches."""

from neuron_sim.render.lighting.render_extension_shard_layout import build
from neuron_sim.runtime.shard.shard_assignment import assign_shards
from neuron_sim.sim import Sim
from tests.render.wiring.test_batch_camera import XML


def test_render_extension_shard_layout_tool():
    sim = Sim(XML, nenv=5, device='reference')
    shards = assign_shards(5, [7, 3], [4])
    layout = sim.tool('render_extension_shard_layout', shards=shards)
    assert layout == build(sim._model, 5, shards)
    assert layout.pixels == 2 * 6 * 8 and len(layout.locations) == 5
    for env in range(5):
        launch, row = divmod(env, 4)
        assert layout.local(env) == (launch, row)
        address = layout.image('raster_rgb', env, 1)
        assert address.global_span == slice((env * 96 + 48) * 3, (env * 96 + 96) * 3)
    dynamic = sim.tool('render_extension_shard_layout', shards=shards, dynamic_tables=('geom_matid',))
    assert dynamic == build(sim._model, 5, shards, dynamic_tables=('geom_matid',)) and dynamic.geom_matid is None
