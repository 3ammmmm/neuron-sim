"""Screen-space ambient occlusion switched on as a render term: the occlusion image is render state."""

from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.render.wiring.test_camera_distortion import attached, published, state

PROBES = dict(radius=.5, bias=.02)


def test_screen_occlusion_term():
    sim = attached(ops.Use('screen_occlusion', **PROBES))
    sim.step()
    images = published(sim)
    expected = ops.reference('screen_occlusion')(images['raster_depth'], images['raster_normal'],
                                                 sim._model.cam_fovy, images['cam_xmat'], **PROBES)
    actual = state(sim, 'render_occlusion')['render_occlusion']
    assert expected.valid_count.any()
    equal(actual, expected.filtered)
