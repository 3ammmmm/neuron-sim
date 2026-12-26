"""Texture lookup by texture_triplanar switched on in the texture step: world-axis projections of the surface."""

import numpy as np
from numpy.testing import assert_allclose as close

from neuron_sim import ops
from neuron_sim.render.wiring import frame
from tests.render.wiring.test_material_atlas import frames, modulated, pixels

LAYOUT = (((4, 4), (2, 2)), ((3, 5),))
TEXTURES = ((np.random.default_rng(21).uniform(0, 1, (4, 4, 3)).astype(np.float32),
             np.random.default_rng(22).uniform(0, 1, (2, 2, 3)).astype(np.float32)),
            (np.random.default_rng(23).integers(0, 256, (3, 5, 3)).astype(np.uint8),))
TABLES = dict(layout=LAYOUT, textures=TEXTURES, texid=[0, 1], normal_texid=[1, -1], scale=[2., .5],
              sharpness=[3., 1.], lod=[.5, 0.])


def test_texture_triplanar_step():
    for sim, images, base, _ in frames('triplanar', TABLES):
        geomid = images['raster_geomid']
        surface = frame.surface(sim._model, images['raster_depth'], geomid, images['cam_xpos'], images['cam_xmat'])
        valid = (geomid >= 0) & surface.valid
        ids = np.where(valid, geomid, -1)
        sample = ops.reference('texture_triplanar')(
            LAYOUT, TEXTURES, pixels(TABLES['texid'], ids, np.int64), pixels(TABLES['normal_texid'], ids, np.int64),
            surface.position, images['raster_normal'], pixels(TABLES['scale'], geomid),
            pixels(TABLES['sharpness'], geomid), pixels(TABLES['lod'], geomid), valid)
        assert sample.sampled.any()
        close(images['raster_rgb'], modulated(base, geomid, sample.rgb, sample.sampled), rtol=1e-6, atol=1e-7)


def test_texture_triplanar_model_textures():
    # without tables the model's own textures are projected; the scene's geoms carry none, so nothing is sampled
    for _, images, base, _ in frames('triplanar', None):
        close(images['raster_rgb'], base, rtol=0, atol=0)
