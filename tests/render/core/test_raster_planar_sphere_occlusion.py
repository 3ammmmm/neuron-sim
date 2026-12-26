"""One off-axis pixel, two independent intersections and one visible surface.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.render.core.raster import reference as raster
from tests.render.core.test_raster import (
    DTYPES,
    OCCLUSION_CAMERA as CAMERA,
    PIXEL,
    PLANE,
    candidates,
    check,
    pixel_ray,
    scene,
)


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize(('case', 'position'), [
    ('sphere-nearer', '.25 .25 -4'),
    ('plane-nearer', '.5 .5 -8'),
    ('projection-miss', '1.0625 1.0625 -4'),
])
def test_pixel_occlusion(dtype, case, position):
    sphere = f'<geom name="ball" type="sphere" size="1" pos="{position}"/>'
    for geometry in ((PLANE,), (sphere,), (PLANE, sphere)):
        mjm, _, model, data = scene(CAMERA + ''.join(geometry), dtype)
        frame = SimpleNamespace(mjm=mjm, model=model, data=data)
        origin, direction = pixel_ray(frame, PIXEL)
        hit, depth = candidates(frame, 0, origin, direction)

        if sphere in geometry:
            ball = mjm.geom('ball').id
            center = data.geom_xpos[0, ball]
            offset = origin + direction * ((center[2] - origin[2]) / direction[2]) - center
            radius = model.geom_size[ball, 0]
            assert np.max(np.abs(offset[:2])) < radius
            clearance = np.linalg.norm(np.cross(center - origin, direction)) / np.linalg.norm(direction)
            if case == 'projection-miss':
                assert clearance > 1.1 * radius and not hit[ball]
            else:
                assert clearance < .5 * radius and hit[ball]
        if PLANE in geometry:
            flat = mjm.geom('flat').id
            assert hit[flat]
            if sphere in geometry and case != 'projection-miss':
                gap = depth[flat] - depth[ball]
                assert (gap if case == 'sphere-nearer' else -gap) > 1

        winner = np.argmin(np.where(hit, depth, np.inf)) if hit.any() else -1
        image = raster.run(model, data)
        assert image.raster_depth.dtype == dtype
        assert image.raster_geomid[PIXEL] == winner, (case, geometry)
        check(image.raster_depth[PIXEL], depth[winner] if winner >= 0 else -1, dtype)
