"""Texture lookup by texture_anisotropic switched on in the texture step: footprint-filtered atlas colour."""

import numpy as np
import pytest
from numpy.testing import assert_allclose as close

from neuron_sim import ops
from tests.render.wiring.test_material_atlas import ATLAS, LAYOUT, coordinates, frames, modulated, pixels, textured

DUVDX = np.broadcast_to(np.array([3 / 16, .5 / 16]), (2, 12, 16, 2))
DUVDY = np.broadcast_to(np.array([0, 1 / 12]), (2, 2, 12, 16, 2))
TABLES = dict(atlas=ATLAS, layout=LAYOUT, texid=[1, 0], duvdx=DUVDX, duvdy=DUVDY, modes=('repeat', 'mirror'),
              max_samples=8)


def test_texture_anisotropic_step():
    for _, images, base, _ in frames('anisotropic', TABLES):
        geomid = images['raster_geomid']
        uv = coordinates()
        rgb, sampled = ops.reference('texture_anisotropic')(
            ATLAS, LAYOUT, pixels(TABLES['texid'], geomid, np.int64), uv,
            np.broadcast_to(DUVDX.astype(np.float32), uv.shape), DUVDY.astype(np.float32), geomid >= 0,
            modes=('repeat', 'mirror'), max_samples=8)
        assert sampled.any()
        close(images['raster_rgb'], modulated(base, geomid, rgb, sampled), rtol=1e-6, atol=1e-7)


def test_texture_anisotropic_options():
    with pytest.raises(ValueError, match='duvdx'):
        textured('anisotropic', dict(TABLES, duvdx=np.zeros((2, 16, 12, 2))))
    with pytest.raises(ValueError, match='need'):
        textured('anisotropic', {key: value for key, value in TABLES.items() if key != 'duvdy'})


def test_texture_anisotropic_environment_axis_is_checked_at_attach():
    """A per-environment derivative table for another environment count is refused when attached."""
    with pytest.raises(ValueError, match='duvdy has 3 environments, the Sim 2'):
        textured('anisotropic', dict(TABLES, duvdy=np.broadcast_to(np.array([0, 1 / 12]), (3, 2, 12, 16, 2))))
