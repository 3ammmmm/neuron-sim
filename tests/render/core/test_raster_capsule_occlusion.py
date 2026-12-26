"""A moving plane brackets a fixed capsule's sidewall and endcap at two pixels.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.render.core.raster import reference as raster
from tests.render.core.test_raster import candidates, pixel_ray
from tests.render.core.test_raster import DTYPES, check, scene
from tests.render.core.test_raster_planar_sphere_occlusion import CAMERA

CAPSULE = '<geom name="capsule" type="capsule" fromto="-1 0 -5 1 0 -5" size="1"/>'


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('surface,col,plane_depths', [
    ('sidewall', 8, (4.030, 4.035)),
    ('endcap', 10, (4.070, 4.075)),
])
def test_capsule_occlusion(dtype, surface, col, plane_depths):
    pixel = (0, 0, 7, col)
    for plane_depth, visible in zip(plane_depths, ('plane', 'capsule'), strict=True):
        plane = f'<geom name="plane" type="plane" size="0 0 .1" pos="0 0 -{plane_depth}"/>'
        mjm, _, model, data = scene(CAMERA + plane + CAPSULE, dtype)
        frame = SimpleNamespace(mjm=mjm, model=model, data=data)
        origin, direction = pixel_ray(frame, pixel)
        hit, depth = candidates(frame, 0, origin, direction)
        assert hit.all()

        capsule = mjm.geom('capsule').id
        rotation = data.geom_xmat[0, capsule]
        local = rotation.T @ (origin + depth[capsule] * direction - data.geom_xpos[0, capsule])
        radius, half_length = model.geom_size[capsule, :2]
        seam_distance = abs(local[2]) - half_length
        assert (seam_distance if surface == 'endcap' else -seam_distance) > .2 * radius
        normal = local.copy()
        normal[2] -= np.clip(local[2], -half_length, half_length)
        assert -np.dot(rotation @ normal, direction) > .5 * radius * np.linalg.norm(direction)

        winner = depth.argmin()
        assert abs(depth[capsule] - depth[mjm.geom('plane').id]) > .001
        assert winner == mjm.geom(visible).id
        image = raster.run(model, data)
        assert image.raster_depth.dtype == dtype
        assert image.raster_geomid[pixel] == winner
        check(image.raster_depth[pixel], depth[winner], dtype)
