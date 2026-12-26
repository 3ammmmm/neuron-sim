"""render_draw_batches as a tool: indexed draws of the instances the model's cameras see."""

import numpy as np

from neuron_sim import ops
from tests.render.wiring.test_external_camera_packet import same, stepped
from tests.render.wiring.test_render_visibility import culled

KEYS = dict(mesh_id=np.array([0, 1, 0], np.int32), material_id=np.array([2, 2, 3], np.int32),
            draw_class=np.zeros(3, np.int32), mesh_range=np.array([[0, 36, 0], [36, 60, 8]], np.int32))


def test_render_draw_batches_tool():
    sim = stepped()
    _, visibility, _ = culled(sim)
    result = sim.tool('render_draw_batches', visibility=visibility, **KEYS)
    same(result, ops.reference('render_draw_batches')(visibility, **KEYS))
    assert result.draw_count.any()
