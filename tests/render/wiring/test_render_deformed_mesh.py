"""render_deformed_mesh as a tool: one deforming mesh per environment placed on the bodies of a stepped simulation."""

import numpy as np
from numpy.testing import assert_allclose as close

from neuron_sim import ops
from tests.render.export.test_render_deformed_mesh import scene
from tests.render.wiring.test_render_pose import moving

INSTANCES = dict(bodyid=np.array([1, 2, -1], np.int32),
                 local_pos=np.array([[0, 0, 0], [0, 0, .05], [0, 0, .05]], np.float32),
                 local_mat=np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)).copy(),
                 scale=np.array([[1, 1, 1], [.5, .5, .5], [2, 2, .1]], np.float32))


def expected(sim, local, tri, visible=None):
    """render_instances of the instance table at the current poses, then render_deformed_mesh on them."""
    poses = sim.read('xpos', 'xmat')
    placed = ops.reference('render_instances')(poses['xpos'], poses['xmat'], instance_id=np.arange(3, dtype=np.int32),
                                               visible=visible, **INSTANCES)
    return poses, ops.reference('render_deformed_mesh')(local, tri, placed.world, placed.visible)


def test_render_deformed_mesh_tool():
    sim = moving()
    local, tri, _ = scene(np.float32, 3)
    visible = np.array([True, False, True])
    for _ in range(2):
        sim.step()
        result = sim.tool('render_deformed_mesh', local=local, tri=tri, visible=visible, **INSTANCES)
        poses, target = expected(sim, local, tri, visible)
        for value, reference in zip(result, target, strict=True):
            np.testing.assert_array_equal(value, reference, strict=True)
        # instance 0 sits on body 1 with an identity local pose and unit scale: it follows the stepped pose
        moved = local @ poses['xmat'][:, 1].swapaxes(-1, -2) + poses['xpos'][:, 1, None]
        close(result.position[:, 0], moved, rtol=1e-5, atol=1e-6)
        assert not result.valid[:, 1].any()
