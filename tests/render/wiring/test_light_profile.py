"""Tabulated point-light profiles switched on in the lighting step: light_profile's intensity scales the light."""

import numpy as np
import pytest
from numpy.testing import assert_allclose as close

from neuron_sim import ops
from neuron_sim.render.lighting.render_light_step.static import LIGHT_FIELDS
from neuron_sim.render.solver import Options
from neuron_sim.render.wiring import frame
from neuron_sim.render.wiring import light_profile as wiring_light_profile
from neuron_sim.sim import Sim
from tests.render.wiring.test_raster_clip import light_step_on_host
from tests.render.wiring.test_shadow_depth_pass import LAMP, SCENE, SPOT

PROFILE = np.outer(np.linspace(2, .2, 9), 1 + .3 * np.cos(np.linspace(0, 2 * np.pi, 12, endpoint=False)))


def attached(nenv=2, **options):
    """A lit two-camera Sim whose blocker slides, with the lighting-step ``options``."""
    sim = Sim(SCENE, nenv=nenv)
    sim.write(qvel=np.linspace(.2, .6, nenv, dtype=np.float32)[:, None])
    sim.attach(Options(lighting=True, **options))
    return sim


def published(sim):
    """The published images and the poses of the last step, and the surface they show."""
    images = sim.read('raster_rgb', 'raster_depth', 'raster_geomid', 'raster_normal', 'cam_xpos', 'cam_xmat',
                      'light_xpos', 'light_xdir', 'xpos', 'xmat', 'geom_xpos', 'geom_xmat')
    hit = frame.surface(sim._model, images['raster_depth'], images['raster_geomid'], images['cam_xpos'],
                        images['cam_xmat'])
    return images, hit


def lights(sim, images):
    """The light arguments of material_lighting, as the lighting step passes them."""
    model = sim._model.cast(np.float32)
    return dict(ambient=model.light_ambient[model.light_active].sum(axis=0), light_xpos=images['light_xpos'],
                light_xdir=images['light_xdir'], **{name: getattr(model, name) for name in LIGHT_FIELDS})


def shade(sim, images, hit, visibility=None, rgb=None, specular=None, shininess=None, normal=None):
    """material_lighting of the published surface with the given material, normal and light weights."""
    if visibility is None:
        visibility = np.ones((*hit.valid.shape, sim._model.nlight), np.float32)
    rgb = hit.base_rgb if rgb is None else rgb
    lit, _ = ops.reference('material_lighting')(
        hit.position, images['raster_normal'] if normal is None else normal, hit.view, hit.valid, rgb,
        hit.specular if specular is None else specular, hit.shininess if shininess is None else shininess,
        np.ones_like(rgb), np.zeros(hit.valid.shape, bool), visibility, **lights(sim, images))
    return lit


def test_light_profile_step():
    sim = attached(light_profiles={LAMP: PROFILE})
    for _ in range(2):
        sim.step()
        images, hit = published(sim)
        intensity = ops.reference('light_profile')(
            hit.position, images['raster_normal'], hit.valid, light_xpos=images['light_xpos'][:, [LAMP]],
            light_xmat=wiring_light_profile.axes(images['light_xdir'][:, [LAMP]]),
            profile=PROFILE[None].astype(np.float32)).intensity
        visibility = np.ones((*hit.valid.shape, sim._model.nlight), np.float32)
        visibility[..., LAMP] = intensity[..., 0]
        assert np.any(intensity[hit.valid] != 1)
        close(images['raster_rgb'], shade(sim, images, hit, visibility), rtol=1e-5, atol=1e-6)


def test_light_profile_options():
    with pytest.raises(ValueError, match='need lighting'):
        Options(shadows=True, light_profiles={LAMP: PROFILE})
    with pytest.raises(ValueError, match='not a point light'):
        attached(light_profiles={SPOT: PROFILE})


@pytest.mark.parametrize('value, message', [
    (-1., 'needs nonnegative intensities'),
    (1e39, 'overflows float32'),
])
def test_light_profile_values_are_checked_at_attach(value, message):
    """A negative intensity, or one the float32 step would turn into inf, is refused when attached."""
    profile = PROFILE.copy()
    profile[0, 0] = value
    with pytest.raises(ValueError, match=f'render Options.light_profiles: light_profiles: light {LAMP} .*{message}'):
        attached(light_profiles={LAMP: profile})


@pytest.mark.simulator
def test_light_profile_on_the_simulator():
    light_step_on_host(light_profiles={LAMP: PROFILE})
