"""Texture lookup by texture_tile_set switched on in the texture step: sparse UV tiles, fixed footprint."""

import numpy as np
import pytest
from numpy.testing import assert_allclose as close

from neuron_sim import ops
from tests.render.wiring.test_material_atlas import coordinates, frames, modulated, pixels, textured
from tests.render.wiring.test_texture_triplanar import LAYOUT, TEXTURES

TILES = {(0, 0): 0, (1, 0): 1, (-1, 0): 1, (0, -1): 0}
OFFSETS = np.array([[0., 0.], [.04, 0.], [0., .03], [-.02, -.02]])
WEIGHTS = np.array([4., 1., 1., 2.])
TABLES = dict(layout=LAYOUT, textures=TEXTURES, tiles=TILES, offsets=OFFSETS, weights=WEIGHTS, lod=[.7, 0.],
              default=[.3, .6, .9])


def test_texture_tile_set_step():
    for _, images, base, _ in frames('tile_set', TABLES):
        geomid = images['raster_geomid']
        uv = coordinates()
        hit = geomid >= 0
        shape = hit.shape
        rgb, _, _, fallback = ops.reference('texture_tile_set')(
            LAYOUT, TEXTURES, TILES, uv, np.broadcast_to(OFFSETS.astype(np.float32), (*shape, 4, 2)),
            np.broadcast_to(WEIGHTS.astype(np.float32), (*shape, 4)), pixels(TABLES['lod'], geomid), hit,
            np.array([.3, .6, .9], np.float32))
        assert fallback[hit].any() and not fallback[hit].all()
        close(images['raster_rgb'], modulated(base, geomid, rgb, hit), rtol=1e-6, atol=1e-7)


def test_texture_tile_set_options():
    with pytest.raises(ValueError, match='offsets'):
        textured('tile_set', dict(TABLES, weights=WEIGHTS[:2]))
