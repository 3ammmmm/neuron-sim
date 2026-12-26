"""instance_light_budget as a tool: the model's lights ranked for each visible instance, with history."""

import numpy as np

from neuron_sim import ops
from tests.render.wiring.test_external_camera_packet import same, stepped
from tests.render.wiring.test_render_visibility import culled


def test_instance_light_budget_tool():
    sim = stepped()
    model = sim._model
    previous = None
    for _ in range(2):
        instances, visibility, _ = culled(sim)
        result = sim.tool('instance_light_budget', world_aabb=visibility.world_aabb, budget=2,
                          instance_id=instances.instance_id, previous=previous, retention=.5)
        lights = sim.read('light_xpos', 'light_xdir')
        expected = ops.reference('instance_light_budget')(
            visibility.world_aabb, instances.instance_id, 1, 2, light_id=np.arange(3, dtype=np.int32),
            light_type=model.light_type.astype(np.int32), light_xpos=lights['light_xpos'],
            light_range=model.light_range, light_intensity=model.light_intensity, light_mask=1,
            light_active=model.light_active.astype(bool), light_xdir=lights['light_xdir'],
            outer_angle=model.light_cutoff, previous=previous, retention=.5)
        same(result, expected)
        assert result.count.any()
        previous = result.history
        sim.step()
    assert result.retained.any()
