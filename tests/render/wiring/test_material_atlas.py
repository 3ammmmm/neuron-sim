"""Texture lookup by material_atlas switched on in the texture step: the atlas colour modulates the frame."""

import numpy as np
import pytest
from numpy.testing import assert_allclose as close

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.runtime.render_chain import IMAGES
from neuron_sim.sim import Sim
from tests.render.wiring.test_raster_clip import on_host
from tests.render.wiring.test_shadow_depth_pass import SCENE

ATLAS = (np.random.default_rng(11).uniform(0, 1, (8, 8, 3)).astype(np.float32),
         np.random.default_rng(12).integers(0, 256, (4, 4, 3)).astype(np.uint8))
LAYOUT = (((0, 0, 4, 4), (0, 0, 2, 2)), ((4, 2, 4, 6), (2, 1, 2, 3)))
BINDINGS = (((0, (1., 1.), (0., 0.), ('repeat', 'clamp')), None, None),
            ((1, (2., 1.5), (.1, -.2), ('mirror', 'repeat')), None, None))
CONSTANTS = np.full((2, 3, 3), .5)
TABLES = dict(atlas=ATLAS, layout=LAYOUT, bindings=BINDINGS, constants=CONSTANTS, matid=[1, 0], lod=[.5, 0.])


def coordinates(nenv=2, seed=5):
    """Normalized UV per pixel of the two 16 x 12 cameras of the scene."""
    return np.random.default_rng(seed).uniform(-.1, 1.1, (nenv, 2, 12, 16, 2)).astype(np.float32)


def textured(lookup='mip', tables=None, nenv=2, **options):
    """A textured two-camera Sim whose blocker slides, publishing every image, with the texture ``lookup``."""
    sim = Sim(SCENE, nenv=nenv)
    sim.write(qvel=np.linspace(.2, .6, nenv, dtype=np.float32)[:, None])
    sim.attach(Options(texture=coordinates(nenv), outputs=IMAGES, texture_lookup=lookup, texture_tables=tables,
                       **options))
    return sim


def frames(lookup, tables, steps=2):
    """Per step: the published images of the ``lookup`` Sim, the frame of an identical Sim with the step's own
    lookup (the scene has no textures, so its hits are the untextured frame) and the time at the step start."""
    sim, plain = textured(lookup, tables), textured()
    for _ in range(steps):
        time = sim.read('time')['time']
        sim.step()
        plain.step()
        images = sim.read('raster_rgb', 'raster_depth', 'raster_geomid', 'raster_normal', 'cam_xpos', 'cam_xmat')
        yield sim, images, plain.read('raster_rgb')['raster_rgb'], time


def pixels(values, geomid, dtype=np.float32):
    """Per-pixel values of a per-geom table; a miss reads zero (ids: -1)."""
    values = np.asarray(values)
    miss = -1 if np.issubdtype(values.dtype, np.integer) else 0
    return np.append(values, miss)[geomid].astype(dtype)


def modulated(base, geomid, color, sampled):
    """The texture step's frame: misses black, sampled hits times the colour, other hits unchanged."""
    rgb = np.where((geomid >= 0)[..., None], base, 0)
    rgb[sampled] *= color[sampled]
    return rgb


def test_material_atlas_step():
    for _, images, base, _ in frames('atlas', TABLES):
        geomid = images['raster_geomid']
        hit = geomid >= 0
        values, _, sampled = ops.reference('material_atlas')(
            ATLAS, LAYOUT, BINDINGS, CONSTANTS.astype(np.float32), pixels(TABLES['matid'], geomid, np.int64),
            coordinates(), pixels(TABLES['lod'], geomid), hit)
        assert sampled[..., 0].any()
        close(images['raster_rgb'], modulated(base, geomid, values[..., 0, :], sampled[..., 0]), rtol=1e-6, atol=1e-7)


def test_material_atlas_options():
    with pytest.raises(ValueError, match='needs texture'):
        Options(lighting=True, texture_lookup='atlas', texture_tables=TABLES)
    with pytest.raises(ValueError, match='needs texture_tables'):
        Options(texture=coordinates(), texture_lookup='atlas')
    with pytest.raises(ValueError, match='constants'):
        textured('atlas', dict(TABLES, constants=np.ones((3, 3, 3))))


@pytest.mark.simulator
def test_material_atlas_on_the_simulator():
    def simulated(**options):
        sim = Sim(SCENE, nenv=2, device='sim')
        sim.write(qvel=np.linspace(.2, .6, 2, dtype=np.float32)[:, None])
        sim.attach(Options(texture=coordinates(), outputs=IMAGES, **options))
        return sim

    sim, plain = simulated(texture_lookup='atlas', texture_tables=TABLES), simulated()
    for _ in range(2):
        sim.step()
        assert on_host('render_texture_step')
        plain.step()
        images = sim.read('raster_rgb', 'raster_geomid')
        geomid = images['raster_geomid']
        values, _, sampled = ops.reference('material_atlas')(
            ATLAS, LAYOUT, BINDINGS, CONSTANTS.astype(np.float32), pixels(TABLES['matid'], geomid, np.int64),
            coordinates(), pixels(TABLES['lod'], geomid), geomid >= 0)
        base = plain.read('raster_rgb')['raster_rgb']
        close(images['raster_rgb'], modulated(base, geomid, values[..., 0, :], sampled[..., 0]), rtol=1e-6, atol=1e-7)
