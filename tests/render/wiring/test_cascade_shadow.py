"""Cascaded shadow maps switched on in the shadow step for the directional light, fitted to each camera."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.render.wiring import shadow_maps
from neuron_sim.runtime.layout_render import _hw
from tests.render.wiring.test_shadow_depth_pass import SIZE, SUN, attached, check, frame, scene

SPLITS, BIAS = (.5, 3., 8.), .002


def cascade(sim, ray, fit, overlap=0.):
    """cascade_shadow of the sun on the frame's surface, maps rendered from the fitted projections.

    Returns the camera arguments, the fitted projections and a record with the cascade, weight and visibility:
    cascade_shadow's own with 'frustum'; otherwise its cascade and weight, and the blend of shadow_filter
    samples of the maps through the fitted projections.
    """
    model, tri, _ = scene(sim, ray)
    dtype = tri.dtype
    height, width = _hw(model)
    camera = (ray.data.cam_xpos.astype(dtype), ray.data.cam_xmat.astype(dtype).reshape(*ray.data.cam_xpos.shape, 3),
              np.asarray(model.cam_fovy, dtype), dtype.type(width / height), ray.data.light_xdir[:, SUN].astype(dtype))
    splits = np.asarray(SPLITS, dtype)
    fitted = shadow_maps.fitted_projection(*camera, splits, overlap, fit, (SIZE, SIZE))
    nenv, ncam, levels = fitted.light_matrix.shape[:3]
    view, projection, near, far = shadow_maps.split(fitted.light_matrix.reshape(nenv, ncam * levels, 4, 4))
    maps = ops.reference('shadow_depth_pass')(
        tri, view.astype(dtype), projection.astype(dtype), near.astype(dtype), far.astype(dtype),
        np.ones(tri.shape[:2], bool), SIZE, SIZE).depth.reshape(nenv, ncam, levels, SIZE, SIZE)
    result = ops.reference('cascade_shadow')(ray.position, ray.valid, *camera, splits, maps, overlap, BIAS)
    if fit == 'frustum':
        return camera, fitted, result
    nenv, ncam = ray.valid.shape[:2]
    samples = ops.reference('shadow_filter')(
        ray.position.reshape(nenv * ncam, -1, 3), fitted.light_matrix.reshape(nenv * ncam, levels, 4, 4),
        maps.reshape(nenv * ncam, levels, SIZE, SIZE), np.full((nenv * ncam, levels), BIAS),
        ray.valid.reshape(nenv * ncam, -1)).visibility.reshape(*ray.valid.shape, levels)
    visibility = np.zeros(ray.valid.shape, samples.dtype)
    for index in np.ndindex(ray.valid.shape):
        level = result.cascade[index]
        if level >= 0:
            weight = result.weight[index]
            following = samples[index][min(level + 1, levels - 1)]
            visibility[index] = (1 - weight) * samples[index][level] + weight * following
    return camera, fitted, SimpleNamespace(cascade=result.cascade, weight=result.weight, visibility=visibility)


def test_cascade_shadow_map():
    sim = attached(shadow_map='cascade', shadow_bias=(BIAS, 0., 0.), cascade={'splits': SPLITS, 'overlap': .2})
    for _ in range(2):
        sim.step()
        ray = frame(sim)
        _, _, expected = cascade(sim, ray, 'frustum', .2)
        assert np.any(expected.cascade == 0) and np.any(expected.cascade == 1)
        check(sim, ray, [SUN], expected.visibility[..., None])


def test_cascade_options():
    with pytest.raises(ValueError, match="cascade goes with"):
        Options(shadows=True, shadow_map='cascade')
    with pytest.raises(ValueError, match='increasing'):
        Options(shadows=True, shadow_map='cascade', cascade=(3., 1.))
    with pytest.raises(ValueError, match='fit is one of'):
        Options(shadows=True, shadow_map='cascade', cascade={'splits': SPLITS, 'fit': 'tight'})
    with pytest.raises(ValueError, match='no overlap'):
        Options(shadows=True, shadow_map='cascade', cascade={'splits': SPLITS, 'fit': 'stable', 'overlap': .1})
