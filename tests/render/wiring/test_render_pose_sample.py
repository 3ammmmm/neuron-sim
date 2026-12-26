"""render_pose_sample as a tool: body poses of two steps sampled between the two pose commits."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.export.render_pose_sample.reference import PoseFrame
from tests.render.wiring.test_render_pose import moving


def committed(sim):
    poses = sim.read('time', 'xpos', 'xquat')
    nenv, nbody = poses['xpos'].shape[:2]
    return PoseFrame(poses['time'], np.broadcast_to(np.arange(nbody), (nenv, nbody)).copy(), poses['xpos'],
                     poses['xquat'])


def check(actual, expected):
    assert type(actual) is type(expected)
    for value, target in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(value, target, strict=True)


def test_render_pose_sample_tool():
    sim = moving()
    sim.step()
    first = sim.tool('render_pose_sample', display_time=sim.read('time')['time'])
    assert not first['sample'].history_valid.any()
    sim.step()
    current = committed(sim)
    display = (first['frame'].time + current.time) / 2
    scale = (1., 2., .5)
    result = sim.tool('render_pose_sample', previous=first['frame'], display_time=display, scale=scale)
    check(result['frame'], current)
    check(result['sample'], ops.reference('render_pose_sample')(current, first['frame'], display, 0., np.eye(3),
                                                                scale))
    assert result['sample'].history_valid.all()
