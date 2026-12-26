"""Texture lookup by texture_sequence switched on in the texture step: frames picked by the step time."""

import numpy as np
import pytest
from numpy.testing import assert_allclose as close

from neuron_sim import ops
from tests.render.wiring.test_material_atlas import coordinates, frames, modulated, textured

FRAME_TIME = np.array([0., .2, .5])
RGB = np.random.default_rng(31).integers(0, 256, (3, 5, 6, 3)).astype(np.uint8)
TABLES = dict(frame_time=FRAME_TIME, rgb=RGB, period=.8, rate=[40., 70.], offset=.1, loop=True, geoms=[False, True])


def test_texture_sequence_step():
    for _, images, base, time in frames('sequence', TABLES):
        geomid = images['raster_geomid']
        valid = geomid == 1
        sample = ops.reference('texture_sequence')(
            FRAME_TIME.astype(np.float32), RGB, np.ones(RGB.shape[:-1], np.float32), np.full(RGB.shape, .5, np.float32),
            np.ones(3, bool), np.asarray(time, np.float32), coordinates(), valid, period=.8,
            rate=np.array([40., 70.]), offset=np.array(.1), loop=np.array(True))
        assert sample.valid.any()
        close(images['raster_rgb'], modulated(base, geomid, sample.rgb, sample.valid), rtol=1e-6, atol=1e-7)


def test_texture_sequence_options():
    with pytest.raises(ValueError, match='frame_time'):
        textured('sequence', dict(TABLES, rgb=RGB[:2]))
    with pytest.raises(ValueError, match='geoms'):
        textured('sequence', dict(TABLES, geoms=[True]))


@pytest.mark.parametrize('changes, message', [
    (dict(rgb=RGB.astype(np.int64)), 'rgb is uint8'),
    (dict(alpha=np.ones(RGB.shape[:-1], np.int64)), 'alpha is uint8'),
    (dict(frame_time=np.array([.1, .2, .5])), 'frame_time increases strictly from zero'),
    (dict(frame_time=np.array([0., .5, .2])), 'frame_time increases strictly from zero'),
    (dict(period=.5), 'period is finite and longer'),
    (dict(period='long'), 'period is a float'),
    (dict(rate=[1., 2., 3.]), r'rate is a scalar or one per environment \(2\)'),
    (dict(offset=np.nan), 'offset is finite'),
    (dict(loop=[True, False, True]), 'loop is a scalar or one per environment'),
])
def test_texture_sequence_tables_are_checked_at_attach(changes, message):
    """Integer layers (which would come out 255 times too bright), bad timing and playback settings of the
    wrong length are refused when attached, naming the key."""
    with pytest.raises(ValueError, match=f"texture_tables for 'sequence': {message}"):
        textured('sequence', dict(TABLES, **changes))
