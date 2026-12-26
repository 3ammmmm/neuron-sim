"""render_instance_lod as a tool: detail levels of visible instances for the model's cameras, with history."""

import numpy as np

from neuron_sim import ops
from tests.render.wiring.test_external_camera_packet import FAR, NEAR, same, stepped
from tests.render.wiring.test_render_visibility import culled

LEVELS = dict(thresholds=(8., 2.), hysteresis=.1)


def test_render_instance_lod_tool():
    sim = stepped()
    previous = None
    for _ in range(2):
        instances, visibility, clip = culled(sim)
        result = sim.tool('render_instance_lod', world_aabb=visibility.world_aabb, visible=visibility.visible,
                          instance_id=instances.instance_id, previous=previous, near=NEAR, far=FAR, **LEVELS)
        expected = ops.reference('render_instance_lod')(
            visibility.world_aabb, visibility.visible, instances.instance_id, clip,
            np.broadcast_to(np.arange(2, dtype=np.int32), (3, 2)), np.array([16, 12], np.float32),
            previous=previous, **LEVELS)
        same(result, expected)
        previous = result.history
        sim.step()
    assert result.history_valid.any()
