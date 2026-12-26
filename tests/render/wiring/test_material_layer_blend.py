"""Material layers switched on in the lighting step: material_layer_blend replaces colour and shininess."""

import numpy as np
import pytest
from numpy.testing import assert_allclose as close

from neuron_sim import ops
from neuron_sim.render.solver import Options
from tests.render.wiring.test_light_profile import attached, published, shade
from tests.render.wiring.test_material_atlas import coordinates

LAYERS = dict(
    rgb=np.array([[[.9, .2, .1], [.1, .3, .9]], [[.2, .8, .2], [.9, .9, .1]]]),
    shininess=np.array([[.1, .8], [.5, .3]]),
    weights=np.array([[1., 3.], [2., 0.]]),
    valid=np.array([[True, True], [True, False]]),
)


def blended(images, hit):
    """material_layer_blend of ``LAYERS`` on the published surface, rows indexed by geom id."""
    geomid = images['raster_geomid']

    def pixels(values):
        return np.concatenate((values, np.zeros_like(values[:1])))[geomid]

    rgb = pixels(LAYERS['rgb'].astype(np.float32))
    local = np.zeros_like(rgb)
    local[..., 2] = 1
    zero = np.zeros_like(hit.base_rgb)
    return ops.reference('material_layer_blend')(
        rgb, pixels(LAYERS['shininess'].astype(np.float32)), local, pixels(LAYERS['weights'].astype(np.float32)),
        pixels(LAYERS['valid']), zero, zero, images['raster_normal'], hit.valid)


def test_material_layer_blend_step():
    sim = attached(layers=LAYERS)
    for _ in range(2):
        sim.step()
        images, hit = published(sim)
        blend = blended(images, hit)
        assert blend.valid[hit.valid].all()
        rgb = np.where(blend.valid[..., None], blend.rgb, hit.base_rgb)
        shininess = np.where(blend.valid, blend.roughness, hit.shininess)
        close(images['raster_rgb'], shade(sim, images, hit, rgb=rgb, shininess=shininess), rtol=1e-5, atol=1e-6)


def test_material_layer_blend_weight_texture_step():
    # three layers weighted by an RGB texture sampled at the frame's raster_uv; the scene has no textures,
    # so the texture step keeps lit hits and blackens misses. Lighting and texture step together only with
    # poses and shadows; those publish their own fields and leave raster_rgb alone
    layers = dict(rgb=np.concatenate((LAYERS['rgb'], LAYERS['rgb'][:, ::-1][:, :1]), axis=1),
                  shininess=np.array([[.1, .8, .4], [.5, .3, .6]]),
                  weight_texture=np.random.default_rng(31).uniform(0, 1, (5, 7, 3)))
    uv = coordinates()
    sim = attached(layers=layers, texture=uv, poses=True, shadows=True)
    for _ in range(2):
        sim.step()
        images, hit = published(sim)
        geomid = images['raster_geomid']

        def pixels(values, geomid=geomid):
            return np.concatenate((values, np.zeros_like(values[:1])))[geomid]

        rgb = pixels(layers['rgb'].astype(np.float32))
        local = np.zeros_like(rgb)
        local[..., 2] = 1
        zero = np.zeros_like(hit.base_rgb)
        blend = ops.reference('material_layer_blend')(
            rgb, pixels(layers['shininess'].astype(np.float32)), local, layers['weight_texture'].astype(np.float32),
            pixels(np.ones((2, 3), bool)), zero, zero, images['raster_normal'], hit.valid, uv=uv)
        assert blend.valid.any()
        lit = shade(sim, images, hit, rgb=np.where(blend.valid[..., None], blend.rgb, hit.base_rgb),
                    shininess=np.where(blend.valid, blend.roughness, hit.shininess))
        close(images['raster_rgb'], np.where((geomid >= 0)[..., None], lit, 0), rtol=1e-5, atol=1e-6)


def test_material_layer_blend_options():
    with pytest.raises(ValueError, match='ngeom'):
        attached(layers=dict(LAYERS, rgb=LAYERS['rgb'][:1]))
    with pytest.raises(ValueError, match='weights or weight_texture'):
        attached(layers={key: value for key, value in LAYERS.items() if key != 'weights'})
    with pytest.raises(ValueError, match='needs texture'):
        Options(lighting=True, layers=dict(LAYERS, weights=None, weight_texture=np.ones((4, 4, 3))))
