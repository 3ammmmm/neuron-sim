"""rolling_shutter_view as a query: markers at chosen exposure rows between a timed pose read and the current state."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sensors.wiring.rolling_camera_projection import POSES, frame_poses
from tests.sensors.wiring.test_depth_point_view import camera_sim, lens, same
from tests.sensors.wiring.test_rolling_camera_projection import _targets


def test_rolling_shutter_view_on_the_simulation_clock():
    """Exposures timed inside the stepped interval are covered; the frame times are the two reads' times."""
    model, sim = camera_sim(lighting=False)
    start = sim.read(*POSES, 'time')
    sim.step(2)
    bodies, points = _targets(model)
    rows = np.array([0, 17, 63])
    height = int(model.cam_resolution[0][1])
    opened = start['time'] + .01
    delay = np.float32(.001)
    result = sim.query('rolling_shutter_view', start=start, bodies=bodies, local_points=points, rows=rows,
                       exposure_start=opened[:, None], line_delay=delay, exposure=.002, near=.1)
    current = sim.read(*POSES, 'time')
    cameras, objects = frame_poses(start, current, bodies)
    frame_times = np.stack((start['time'], current['time']), axis=-1)
    expected = ops.reference('rolling_shutter_view')(cameras, objects, points, lens(model), frame_times, height, rows,
                                                     exposure_start=opened[:, None], line_delay=delay, exposure=.002,
                                                     near=.1)
    same(result, expected)
    assert_array_equal(result.time_valid, True)
    assert result.valid.any()
