"""camera_lens as a query: world points to pixels and pixels to world rays with the current camera poses."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.render.wiring.test_batch_camera import BOX, XML


def test_camera_lens_query():
    sim = Sim(XML, nenv=2, device='reference')
    sim.forward()
    state = sim.read('geom_xpos', 'cam_xpos')
    points = np.repeat(state['geom_xpos'][:, None, BOX:BOX + 1], 2, axis=1)
    projected = sim.query('camera_lens', points=points)
    expected = ops.reference('camera_lens', 'project')(sim._model, sim._data, points)
    np.testing.assert_array_equal(projected['pixels'], expected.pixels)
    np.testing.assert_array_equal(projected['valid'], expected.valid)
    assert projected['valid'].all()
    np.testing.assert_allclose(projected['pixels'][:, 0, 0], np.broadcast_to((3.5, 2.5), (2, 2)), atol=1e-4)

    rays = sim.query('camera_lens', pixels=projected['pixels'])
    expected = ops.reference('camera_lens', 'rays')(sim._model, sim._data, projected['pixels'])
    for name in ('ray_pnt', 'ray_vec', 'valid'):
        np.testing.assert_array_equal(rays[name], getattr(expected, name))
    direction = points - state['cam_xpos'][:, :, None]
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    assert rays['valid'].all()
    np.testing.assert_allclose(rays['ray_vec'], direction, atol=1e-4)
    np.testing.assert_array_equal(rays['ray_pnt'], np.broadcast_to(state['cam_xpos'][:, :, None], points.shape))
