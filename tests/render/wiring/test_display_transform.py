"""Display transform switched on as a render term: the display RGBA is render state after every step."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.solver import Options
from tests.render.wiring.test_auto_exposure import METERING
from tests.render.wiring.test_camera_distortion import attached, published, state


def rgba(result):
    return np.concatenate((result.encoded, result.alpha[..., None]), axis=-1)


def test_display_transform_term():
    sim = attached('display_transform', exposure=1.5)
    sim.step()
    images = published(sim)
    exposure = np.full(images['raster_depth'].shape[:2], 1.5, np.float32)
    expected = ops.reference('display_transform')(images['raster_rgb'], exposure, images['raster_geomid'] >= 0)
    equal(state(sim, 'render_display')['render_display'], rgba(expected))


def test_display_after_auto_exposure():
    sim = attached(ops.Use('auto_exposure', **METERING), 'display_transform')
    sim.step()
    images = published(sim)
    exposure = state(sim, 'render_exposure')['render_exposure']
    expected = ops.reference('display_transform')(images['raster_rgb'], exposure, images['raster_geomid'] >= 0)
    equal(state(sim, 'render_display')['render_display'], rgba(expected))


def test_exposure_needs_a_reader():
    with pytest.raises(ValueError, match='exposure'):
        Options(lighting=True, exposure=2.0)
