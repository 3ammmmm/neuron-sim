"""render_instances as a tool: an external instance table placed at the current body poses."""

import numpy as np

from neuron_sim import ops
from tests.render.wiring.test_external_camera_packet import same, stepped

TABLE = dict(bodyid=np.array([1, 2, -1], np.int32),
             local_pos=np.array([[0, 0, 0], [0, 0, .05], [0, 0, .05]], np.float32),
             local_mat=np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)).copy(),
             scale=np.array([[1, 1, 1], [.5, .5, .5], [2, 2, .1]], np.float32),
             instance_id=np.array([10, 11, 12], np.int32))
BOX = np.array([0, 0, 0, .2, .2, .2], np.float32)


def test_render_instances_tool():
    sim = stepped()
    result = sim.tool('render_instances', **TABLE)
    poses = sim.read('xpos', 'xmat')
    same(result, ops.reference('render_instances')(poses['xpos'], poses['xmat'], **TABLE))
    np.testing.assert_array_equal(result.world[:, 0, :3, 3], poses['xpos'][:, 1])
    np.testing.assert_array_equal(result.world[:, 2, :3, 3], np.broadcast_to([0, 0, .05], (3, 3)).astype(np.float32))
    assert result.visible.all()
