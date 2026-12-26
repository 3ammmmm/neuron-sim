"""render_instance_delta as a tool: what changed in the packed visible instances between two steps."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.export.render_instance_delta.reference import InstanceFrame
from tests.render.wiring.test_external_camera_packet import same, stepped
from tests.render.wiring.test_render_visibility import culled


def packed(sim):
    _, visibility, _ = culled(sim)
    shape = visibility.instance_id.shape
    return InstanceFrame(visibility.instance_id, np.zeros(shape, np.int32), visibility.transform,
                         np.zeros(shape, np.int32), visibility.count,
                         np.broadcast_to(np.arange(shape[1], dtype=np.int32), shape[:2]).copy())


def test_render_instance_delta_tool():
    sim = stepped()
    first = packed(sim)
    sim.step()
    second = packed(sim)
    result = sim.tool('render_instance_delta', current=second, previous=first)
    same(result, ops.reference('render_instance_delta')(second, first))
    assert result.pose.count.any()
