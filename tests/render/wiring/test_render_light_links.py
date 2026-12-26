"""render_light_links as a tool: layer-linked instance sets for the model's cameras and lights."""

import numpy as np

from neuron_sim import ops
from tests.render.wiring.test_external_camera_packet import same, stepped
from tests.render.wiring.test_render_visibility import culled

LINKS = dict(instance_layer=np.array([1, 3, 2], np.uint64), light_layer=np.array([1, 2, 2], np.uint64),
             cast_shadow=np.array([True, False, True]))


def test_render_light_links_tool():
    sim = stepped()
    instances, visibility, _ = culled(sim)
    result = sim.tool('render_light_links', instance_id=instances.instance_id, camera_visible=visibility.visible,
                      **LINKS)
    expected = ops.reference('render_light_links')(
        instances.instance_id, LINKS['instance_layer'], np.ones(2, np.uint64), LINKS['light_layer'],
        LINKS['cast_shadow'], True, enabled=True, light_active=sim._model.light_active.astype(bool),
        camera_visible=visibility.visible)
    same(result, expected)
    assert result.receivers.count.any()
