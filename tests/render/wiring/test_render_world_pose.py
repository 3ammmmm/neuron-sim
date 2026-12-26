"""render_world_pose as a tool: the kernel gather of selected world poses of a stepped simulation."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.render.wiring.test_render_pose import moving

SELECTION = {'body_ids': (2, 0, 1), 'geom_ids': (1, -1), 'cam_ids': (1, 0)}
NAMES = {'body': ('ball', 'world', 'box'), 'geom': ('sphere', ''), 'cam': ('mounted', 'overview')}
KINDS = (('body', 'body_ids', ('xpos', 'xmat')), ('geom', 'geom_ids', ('geom_xpos', 'geom_xmat')),
         ('cam', 'cam_ids', ('cam_xpos', 'cam_xmat')))


def test_render_world_pose_needs_a_kernel_device():
    sim = moving()
    sim.step()
    with pytest.raises(ops.DeviceUnavailable, match='render_pose'):
        sim.tool('render_world_pose', **SELECTION)


@pytest.mark.simulator
def test_render_world_pose_tool():
    sim = moving(device='sim')
    sim.step()
    frame = sim.tool('render_world_pose', **SELECTION)
    poses = sim.read(*(name for _, _, names in KINDS for name in names))
    for kind, key, names in KINDS:
        ids = np.array(SELECTION[key])
        assert getattr(frame, f'{kind}_names') == NAMES[kind]
        for name in names:
            expected = poses[name][:, np.maximum(ids, 0)]
            expected[:, ids < 0] = 0
            np.testing.assert_array_equal(getattr(frame, name), expected, strict=True)
