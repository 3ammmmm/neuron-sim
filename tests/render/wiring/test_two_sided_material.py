"""Two-sided shading switched on in the lighting step: two_sided_material replaces material_lighting."""

import numpy as np
import pytest
from numpy.testing import assert_allclose as close

from neuron_sim import ops
from tests.render.wiring.test_light_profile import attached, lights, published

TWO_SIDED = dict(two_sided=np.array([False, True]), back_rgb=np.array([[.2, .2, .9], [.9, .9, .2]]),
                 transmission=np.array([[0, 0, 0], [.4, .2, .1]]))


def test_two_sided_material_step():
    sim = attached(two_sided=TWO_SIDED)
    for _ in range(2):
        sim.step()
        images, hit = published(sim)
        geomid = images['raster_geomid']

        def pixels(values, dtype=np.float32, *, geomid=geomid):
            return np.concatenate((values, np.zeros_like(values[:1])))[geomid].astype(dtype)

        side = ops.reference('two_sided_material', 'MaterialSide')
        neutral, unsampled = np.full_like(hit.base_rgb, .5), np.zeros(hit.valid.shape, bool)
        front = side(hit.base_rgb, pixels(TWO_SIDED['transmission']), hit.specular, hit.shininess, neutral, unsampled)
        back = side(pixels(TWO_SIDED['back_rgb']), np.zeros_like(hit.base_rgb), hit.specular, hit.shininess, neutral,
                    unsampled)
        shaded = ops.reference('two_sided_material')(
            hit.position, images['raster_normal'], np.zeros_like(hit.position), np.ones(hit.valid.shape, np.float32),
            hit.view, hit.valid, pixels(TWO_SIDED['two_sided'], bool), front, back,
            np.ones((*hit.valid.shape, sim._model.nlight), np.float32), **lights(sim, images))
        assert shaded.valid[hit.valid].all()
        close(images['raster_rgb'], shaded.rgb, rtol=1e-5, atol=1e-6)


def test_two_sided_material_options():
    with pytest.raises(ValueError, match='back_rgb'):
        attached(two_sided=dict(TWO_SIDED, back_rgb=np.ones((5, 3))))


@pytest.mark.parametrize('key, value, message', [
    ('two_sided', np.array([.5, 0.]), 'two_sided two_sided is a bool mask'),
    ('two_sided', 'no', 'two_sided two_sided is a bool mask'),
    ('back_rgb', np.array([[np.nan, 0, 0], [0, 0, 0]]), 'back_rgb is finite'),
    ('back_specular', np.array([1e39, 0]), 'back_specular is finite'),
    ('back_shininess', np.array([-1., 0]), 'back_shininess is finite and nonnegative'),
    ('transmission', np.array([[2., 0, 0], [0, 0, 0]]), r'transmission is in \[0, 1\]'),
    ('back_transmission', np.array([[0, -.1, 0], [0, 0, 0]]), r'back_transmission is in \[0, 1\]'),
    ('back_rgb', [['a', 'b', 'c'], [0, 0, 0]], 'back_rgb is a float array'),
])
def test_two_sided_material_values_are_checked_at_attach(key, value, message):
    """Values that would shade NaN or add energy, and masks that are not boolean, are refused when attached."""
    with pytest.raises(ValueError, match=f'render Options.two_sided: two_sided {message}'):
        attached(two_sided=dict(TWO_SIDED, **{key: value}))
