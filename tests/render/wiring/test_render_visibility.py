"""render_visibility as a tool: external instances culled against the model's cameras."""

import numpy as np

from neuron_sim import ops
from tests.render.wiring.test_external_camera_packet import FAR, NEAR, same, stepped
from tests.render.wiring.test_render_instances import BOX, TABLE


def culled(sim):
    instances = sim.tool('render_instances', **TABLE)
    visibility = sim.tool('render_visibility', instances=instances, local_aabb=BOX, near=NEAR, far=FAR)
    clip = sim.tool('external_camera_packet', near=NEAR, far=FAR).view_projection
    return instances, visibility, clip


def test_render_visibility_tool():
    sim = stepped()
    instances, visibility, clip = culled(sim)
    expected = ops.reference('render_visibility')(instances.world, BOX, clip, instances.instance_id, 1, 1,
                                                  instances.visible)
    same(visibility, expected)
    assert visibility.count.any()
    layered = sim.tool('render_visibility', transform=instances.world, instance_id=instances.instance_id,
                       local_aabb=BOX, clip=clip, instance_layer=np.array([1, 2, 1]), camera_layer=np.array([1, 2]))
    same(layered, ops.reference('render_visibility')(instances.world, BOX, clip, instances.instance_id,
                                                     np.array([1, 2, 1]), np.array([1, 2]), True))
