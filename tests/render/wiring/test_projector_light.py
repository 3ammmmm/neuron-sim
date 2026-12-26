"""Pattern projectors switched on as a render term: projector_light's light is added to the frame after every step."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose as close
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.render.wiring import projector_light as wiring_projector_light
from neuron_sim.render.wiring import shadow_maps
from neuron_sim.runtime import executor
from tests.render.wiring.test_light_profile import attached, published
from tests.render.wiring.test_raster_clip import simulated
from tests.render.wiring.test_shadow_depth_pass import SIZE

BIAS = .002
PROJECTOR = dict(
    light_xpos=np.array([[.1, .1, 3.]], np.float32), light_xmat=np.eye(3, dtype=np.float32)[None],
    light_projection=shadow_maps.perspective(np.tan(np.deg2rad(35.)), np.array([.5]), np.array([6.]))
    .astype(np.float32),
    near=np.array([.5], np.float32), far=np.array([6.], np.float32),
    light_diffuse=np.array([[1.2, 1., .8]], np.float32), light_specular=np.array([[.2, .2, .2]], np.float32),
    texture=np.array([[[[1, .2, .2], [.2, 1, .2]], [[.2, .2, 1], [1, 1, 1]]]], np.float32),
)


def projected(sim, images, hit):
    """projector_light of ``PROJECTOR`` on the published surface, shadows on a shadow_depth_pass map."""
    model = sim._model.cast(np.float32)
    nenv = hit.valid.shape[0]
    tri = shadow_maps.triangles(model, SimpleNamespace(**images), np.float32)
    xpos = np.broadcast_to(PROJECTOR['light_xpos'], (nenv, 1, 3))
    xmat = np.broadcast_to(PROJECTOR['light_xmat'], (nenv, 1, 3, 3))
    view = shadow_maps._look(xmat.swapaxes(-1, -2), xpos).astype(np.float32)
    near, far = (np.broadcast_to(PROJECTOR[name], (nenv, 1)) for name in ('near', 'far'))
    maps = ops.reference('shadow_depth_pass')(
        tri, view, np.broadcast_to(PROJECTOR['light_projection'], view.shape), near, far,
        np.ones(tri.shape[:2], bool), SIZE, SIZE).depth
    return ops.reference('projector_light')(
        hit.position, images['raster_normal'], hit.view, hit.valid, hit.base_rgb, hit.specular, hit.shininess,
        light_xpos=xpos, light_xmat=xmat, light_projection=PROJECTOR['light_projection'],
        light_diffuse=PROJECTOR['light_diffuse'], light_specular=PROJECTOR['light_specular'],
        texture=PROJECTOR['texture'], depth=maps, bias=np.float32(BIAS))


def test_projector_light_term():
    sim = attached(terms=(ops.Use('projector_light', **PROJECTOR),), shadow_size=SIZE, shadow_bias=(BIAS, 0., 0.))
    for _ in range(2):
        sim.step()
        images, hit = published(sim)
        added = projected(sim, images, hit)
        assert np.any(added.projected) and np.any(added.shadow.visibility[added.projected] == 0)
        actual = sim.solver('render').read('render_rgb', 'render_depth', 'render_geomid')
        close(actual['render_rgb'], images['raster_rgb'] + added.rgb, rtol=1e-5, atol=1e-6)
        equal(actual['render_depth'], images['raster_depth'])
        equal(actual['render_geomid'], images['raster_geomid'])


@pytest.mark.parametrize('device', ['reference', 'sim'])
def test_projector_light_maps_on_the_host(monkeypatch, device):
    """The depth maps are the NumPy reference on the host, on cpu and on the simulator: the kernel takes the
    whole map in on-chip memory, which overflows at the default shadow_size."""
    seen = []

    def maps(model, tri, view, projection, near, far, size, route=None):
        scope = executor._SCOPE.get()
        seen.append((route is None, None if scope is None else scope.device))
        return np.ones((*view.shape[:2], size, size), np.float32)

    monkeypatch.setattr(shadow_maps, 'depth_maps', maps)
    view = np.broadcast_to(np.eye(4, dtype=np.float32), (2, 1, 4, 4))
    near, far = np.full((2, 1), .5, np.float32), np.full((2, 1), 6., np.float32)
    depth = wiring_projector_light.depth_maps(None, np.zeros((2, 1, 3, 3), np.float32), view, view, near, far, 4,
                                              device)
    assert depth.shape == (2, 1, 4, 4)
    assert seen == [(True, None)]
    assert executor._SCOPE.get() is None


def test_projector_light_maps_refuse_trainium():
    view = np.broadcast_to(np.eye(4, dtype=np.float32), (2, 1, 4, 4))
    near, far = np.full((2, 1), .5, np.float32), np.full((2, 1), 6., np.float32)
    with pytest.raises(NotImplementedError, match='projector_light'):
        wiring_projector_light.depth_maps(None, np.zeros((2, 1, 3, 3), np.float32), view, view, near, far, 4, 'trn')


def test_projector_light_term_is_refused_on_trainium():
    """Options refuses the term at attach on trainium, naming shadow_size, before anything is built."""
    options = Options(lighting=True, terms=(ops.Use('projector_light', **PROJECTOR),))
    with pytest.raises(NotImplementedError, match='projector_light.*shadow_size=256'):
        options.attach(SimpleNamespace(_device='trn'))


@pytest.mark.simulator
def test_projector_light_term_on_the_simulator(monkeypatch):
    """On the simulator the maps and the shading are the NumPy references on the host, at the default
    shadow_size (256 texels a side), which the whole-map kernels cannot hold in on-chip memory."""
    scopes = []
    original = shadow_maps.depth_maps

    def maps(*args, **kwargs):
        scopes.append((executor._SCOPE.get(), args[7] if len(args) > 7 else kwargs.get('route')))
        return original(*args, **kwargs)

    monkeypatch.setattr(shadow_maps, 'depth_maps', maps)
    sim = simulated(terms=(ops.Use('projector_light', **PROJECTOR),), shadow_bias=(BIAS, 0., 0.))
    sim.step()
    images, hit = published(sim)
    actual = sim.solver('render').read('render_rgb')['render_rgb']
    assert np.isfinite(actual).all()
    assert scopes and all(scope is None and route is None for scope, route in scopes)
    assert np.any(actual != images['raster_rgb'])
