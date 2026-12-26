"""render_motion as a tool: screen motion of the bodies between two steps, seen by the model's cameras."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.export.render_motion.reference import MotionFrame
from tests.render.wiring.test_render_pose import moving
from tests.render.wiring.test_render_pose_sample import check

POINTS = np.array([[0., 0., 0.], [.1, 0., .05]], np.float32)


def world_to_clip(sim):
    poses = sim.read('cam_xpos', 'cam_xmat')
    packet = ops.reference('external_camera_packet')(poses['cam_xpos'], poses['cam_xmat'], (8., 8., 4., 3.),
                                                     (0., 0., 8., 6.), .05, 20.)
    return packet.view_projection


def test_render_motion_tool():
    sim = moving()
    sim.step()
    first = sim.tool('render_motion', world_to_clip=world_to_clip(sim), local_points=POINTS)
    assert not first['motion'].history_valid.any()
    sim.step()
    clip = world_to_clip(sim)
    result = sim.tool('render_motion', world_to_clip=clip, local_points=POINTS, previous=first['frame'])
    poses = sim.read('xpos', 'xmat')
    nenv, nbody = poses['xpos'].shape[:2]
    ncam = clip.shape[1]
    transform = np.concatenate((poses['xmat'], poses['xpos'][..., None]), axis=-1)
    current = MotionFrame(np.broadcast_to(np.arange(nbody, dtype=np.int32), (nenv, ncam, nbody)).copy(),
                          np.broadcast_to(transform[:, None], (nenv, ncam, nbody, 3, 4)).copy(),
                          np.full((nenv, ncam), nbody, np.int32), clip,
                          np.broadcast_to(np.arange(ncam, dtype=np.int32), (nenv, ncam)).copy())
    check(result['frame'], current)
    check(result['motion'], ops.reference('render_motion')(current, first['frame'], POINTS))
    assert (result['motion'].previous_slot == np.arange(nbody)).all()
