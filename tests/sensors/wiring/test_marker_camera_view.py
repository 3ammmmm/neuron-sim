"""marker_camera_view as a query: body-fixed markers projected into the model's cameras from the current poses."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sensors.wiring.test_depth_point_view import camera_sim, lens, same


def _markers(model):
    """The amber and jade sites, inside their boxes, seen from both cameras."""
    bodies = np.array([model.body(name).id for name in ('amber', 'jade')] * 2)
    cameras = np.repeat(np.arange(model.ncam), 2)
    points = np.array([model.site(name).pos for name in ('amber', 'jade')] * 2, np.float32)
    return bodies, cameras, points


def test_marker_camera_view_projects_markers():
    model, sim = camera_sim(lighting=False)
    bodies, cameras, points = _markers(model)
    result = sim.query('marker_camera_view', bodyid=bodies, camid=cameras, local_points=points, near=.1)
    state = sim.read('xpos', 'xmat', 'cam_xpos', 'cam_xmat')
    width, height = model.cam_resolution[0]
    expected = ops.reference('marker_camera_view')(state['xpos'], state['xmat'], state['cam_xpos'], state['cam_xmat'],
                                                   bodies, cameras, points, lens(model), int(width), int(height),
                                                   near=.1)
    same(result, expected)
    assert result.valid.any() and not result.occluded.any()


def test_marker_camera_view_occlusion_by_the_published_depth():
    """Markers inside the boxes lie behind the box faces the raster imaged from the same poses."""
    model, sim = camera_sim()
    bodies, cameras, points = _markers(model)
    result = sim.query('marker_camera_view', bodyid=bodies, camid=cameras, local_points=points, occlusion=True)
    state = sim.read('xpos', 'xmat', 'cam_xpos', 'cam_xmat', 'raster_depth')
    width, height = model.cam_resolution[0]
    expected = ops.reference('marker_camera_view')(state['xpos'], state['xmat'], state['cam_xpos'], state['cam_xmat'],
                                                   bodies, cameras, points, lens(model), int(width), int(height),
                                                   raster_depth=state['raster_depth'])
    same(result, expected)
    assert result.valid.any()
    assert_array_equal(result.occluded, result.valid)
