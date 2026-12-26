"""Shadow-mapped spot lights switched on in the lighting step: spotlight_shading replaces the step's cone."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose as close

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.render.wiring import shadow_maps
from tests.render.wiring.test_light_profile import attached, published, shade
from tests.render.wiring.test_raster_clip import light_step_on_host
from tests.render.wiring.test_shadow_depth_pass import SIZE, SPOT

BIAS = .002


def spot(sim, images, hit):
    """spotlight_shading of the spot light on the published surface, with a shadow_depth_pass map of the scene."""
    model = sim._model.cast(np.float32)
    tri = shadow_maps.triangles(model, SimpleNamespace(**images), np.float32)
    points = shadow_maps.map_points(tri, hit)
    view, projection, near, far = shadow_maps.light_views(model, SimpleNamespace(**images), np.array([SPOT]), points)
    maps = ops.reference('shadow_depth_pass')(
        tri, view.astype(np.float32), projection.astype(np.float32), near.astype(np.float32),
        far.astype(np.float32), np.ones(tri.shape[:2], bool), SIZE, SIZE).depth
    cutoff = np.asarray(model.light_cutoff, np.float32)[[SPOT]]
    return ops.reference('spotlight_shading')(
        hit.position, images['raster_normal'], hit.view, hit.valid, hit.base_rgb, hit.specular, hit.shininess,
        light_xpos=images['light_xpos'][:, [SPOT]], light_xdir=images['light_xdir'][:, [SPOT]],
        light_diffuse=np.asarray(model.light_diffuse, np.float32)[[SPOT]],
        light_specular=np.asarray(model.light_specular, np.float32)[[SPOT]], inner_angle=cutoff, outer_angle=cutoff,
        light_matrix=(projection @ view).astype(np.float32), depth=maps, bias=np.float32(BIAS))


def test_spotlight_shading_step():
    sim = attached(spotlight='shadow_map', shadow_size=SIZE, shadow_bias=(BIAS, 0., 0.))
    for _ in range(2):
        sim.step()
        images, hit = published(sim)
        shaded = spot(sim, images, hit)
        visibility = np.ones((*hit.valid.shape, sim._model.nlight), np.float32)
        visibility[..., SPOT] = 0
        assert np.any(shaded.shadow.visibility[..., 0][hit.valid] == 0)
        close(images['raster_rgb'], shade(sim, images, hit, visibility) + shaded.rgb, rtol=1e-5, atol=1e-6)


def test_spotlight_options():
    with pytest.raises(ValueError, match="spotlight is 'cone' or 'shadow_map'"):
        Options(lighting=True, spotlight='pcf')
    with pytest.raises(ValueError, match='need lighting'):
        Options(shadows=True, spotlight='shadow_map')
    with pytest.raises(ValueError, match='need a shadow_map'):
        Options(lighting=True, shadow_size=64)
    assert Options(lighting=True, spotlight='shadow_map', shadow_size=64).shadow_size == 64


@pytest.mark.simulator
def test_spotlight_shading_on_the_simulator():
    light_step_on_host(spotlight='shadow_map')
