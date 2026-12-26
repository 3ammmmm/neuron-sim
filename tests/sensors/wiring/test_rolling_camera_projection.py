"""rolling_camera_projection as a query: markers imaged row by row between a pose read and the current poses."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sensors.wiring.rolling_camera_projection import POSES, frame_poses
from tests.sensors.wiring.test_depth_point_view import camera_sim, lens, same


def moved(steps=2):
    """The camera rig scene, its poses read once, then stepped again."""
    model, sim = camera_sim(lighting=False)
    start = sim.read(*POSES)
    sim.step(steps)
    return model, sim, start


def _targets(model):
    bodies = np.array([model.body(name).id for name in ('amber', 'jade')])
    points = np.array([[model.site(name).pos, (0, 0, 0)] for name in ('amber', 'jade')], np.float32)
    return bodies, points


def test_rolling_camera_projection_over_the_frame():
    model, sim, start = moved()
    bodies, points = _targets(model)
    result = sim.query('rolling_camera_projection', start=start, bodies=bodies, local_points=points, near=.1)
    cameras, objects = frame_poses(start, sim.read(*POSES), bodies)
    height = int(model.cam_resolution[0][1])
    expected = ops.reference('rolling_camera_projection')(cameras, objects, points, lens(model), height, near=.1)
    same(result, expected)
    assert result.valid.any()
    assert result.time.shape == (3, model.ncam, height)


def test_rolling_camera_projection_frame_ends():
    """Rows sampled at the start (or the end) of the frame see the camera at the read (or the current) position."""
    model, sim, start = moved()
    bodies, points = _targets(model)
    current = sim.read('cam_xpos')['cam_xpos']
    for offset, position in ((0., start['cam_xpos']), (1., current)):
        result = sim.query('rolling_camera_projection', start=start, bodies=bodies, local_points=points,
                           offset=offset, span=0.)
        assert_array_equal(result.cam_pos, np.broadcast_to(position[:, :, None], result.cam_pos.shape))
