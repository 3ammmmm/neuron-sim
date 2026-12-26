"""render_lens_distortion as a tool: sampling maps and ideal rays for the cameras of the simulation."""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout_render import pixel_dir
from neuron_sim.sim import Sim
from tests.render.wiring.test_batch_camera import XML


def test_render_lens_distortion_tool():
    sim = Sim(XML, nenv=2, device='reference')
    coefficients = np.array([[.08, -.01, .002, -.001, 0], [-.05, .01, 0, 0, .001]])
    lens = sim.tool('render_lens_distortion', coefficients=coefficients)
    focal = 6 / (2 * np.tan(np.deg2rad(np.asarray(sim._model.cam_fovy, np.float64)) / 2))
    camera = np.stack((focal, focal, np.full(2, 4.), np.full(2, 3.)), axis=-1)
    intrinsics = np.broadcast_to(camera, (2, 2, 4)).astype(np.float32)
    expected = ops.reference('render_lens_distortion')(intrinsics, coefficients, 8, 6, True, inverse=True)
    for actual, wanted in zip(lens, expected, strict=True):
        np.testing.assert_array_equal(actual, wanted)
    assert lens.sample_xy.shape == (2, 2, 6, 8, 2) and lens.valid.any()

    identity = sim.tool('render_lens_distortion', coefficients=np.zeros(5))
    rows, cols = np.indices((6, 8)) + .5
    assert identity.valid.all()
    np.testing.assert_array_equal(identity.sample_xy[..., 0], np.broadcast_to(cols, (2, 2, 6, 8)))
    np.testing.assert_array_equal(identity.sample_xy[..., 1], np.broadcast_to(rows, (2, 2, 6, 8)))
    for cam in range(2):
        np.testing.assert_allclose(identity.ray[:, cam], np.broadcast_to(pixel_dir(sim._model, cam), (2, 6, 8, 3)),
                                   atol=1e-6)
