"""The ellipsoid occlusion pose pair, with independent C intersections and float32 raster pixels."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.render.core.raster import reference as raster
from tests.render.core.test_raster_setup import execute
from tests.render.core.test_raster import CONTROL
from tests.render.core.test_raster_planar_sphere_occlusion import CAMERA, PIXEL, PLANE
from tests.render.core.test_raster import candidates, pixel_ray
from tests.render.core.test_raster import scene

MISS = (0, 0, 0, 0)


@pytest.fixture(scope='module')
def samples():
    cases = {}
    away = '<geom name="flat" type="plane" size=".1 .1 .1" pos="20 0 -5"/>'
    for angle, plane in ((0, PLANE), (72, PLANE), (72, away)):
        oval = (f'<geom name="oval" type="ellipsoid" pos=".52 .36 -5.8" '
                f'size="1.37 .71 .43" axisangle="0 1 0 {angle}"/>')
        world = CAMERA + plane + oval
        if plane == away:
            world = f'<body pos="2 -1 3">{world}</body>'
        mjm, _, model, data = scene(world, np.float32)
        frame = SimpleNamespace(mjm=mjm, model=model, data=data)
        image = raster.run(model, data)
        flat, ellipsoid = mjm.geom('flat').id, mjm.geom('oval').id
        for pixel in (PIXEL, CONTROL, MISS):
            origin, direction = pixel_ray(frame, pixel)
            hit, depth = candidates(frame, 0, origin, direction)
            assert hit[flat] == (plane == PLANE)
            if pixel == PIXEL:
                assert hit[ellipsoid]
                if hit[flat]:
                    gap = depth[ellipsoid] - depth[flat]
                    assert (gap if angle == 0 else -gap) > .25
            if pixel == MISS:
                assert not hit[ellipsoid]
            winner = np.argmin(np.where(hit, depth, np.inf)) if hit.any() else -1
            if pixel == CONTROL and hit[flat]:
                assert winner == flat
            prior_id = flat if hit[flat] else -1
            inputs = (origin, direction, data.geom_xpos[0, ellipsoid], data.geom_xmat[0, ellipsoid],
                      depth[flat], prior_id)
            cases[angle, pixel, plane == PLANE] = (inputs, (depth[winner] if winner >= 0 else -1., winner),
                                                   (image.raster_depth[pixel], image.raster_geomid[pixel]))
    return model, cases


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize(('count', 'keys'), [
    (1, [(0, PIXEL, True)]), (1, [(72, PIXEL, True)]), (7, [(72, MISS, True)]),
    (129, [(0, PIXEL, True), (72, PIXEL, True), (72, MISS, True), (0, CONTROL, True),
           (72, CONTROL, True), (72, PIXEL, False), (72, MISS, False)]),
], ids=['unrotated', 'rotated', 'miss', 'mixed'])
def test_pixel(samples, count, keys, compiled, tmp_path):
    from neuron_sim.render.core import raster_ellipsoid_pixel as kernel
    from tests.support import kernel_contract_checks as _testing

    model, cases = samples
    built = kernel.build(model, G=(count + 127) // 128)
    rows = [cases[keys[index % len(keys)]] for index in range(count)]
    inputs = []
    for index, (shape, dtype) in enumerate(zip(built.shapes, built.dtypes, strict=True)):
        values = np.asarray([row[0][index] for row in rows], dtype=dtype).reshape(count, *shape[2:])
        packed = np.broadcast_to(values[0], shape).copy()
        packed.reshape(-1, *shape[2:])[:count] = values
        inputs.append(packed)
    if compiled:
        outputs = execute(built, inputs, True, tmp_path)
    else:
        with _testing.simulator_only():
            outputs = execute(built, inputs, False, tmp_path)
    actual = {name: field.reshape(-1)[:count] for name, field in zip(built.writes, outputs, strict=True)}
    for source in (1, 2):
        depths, ids = zip(*(row[source] for row in rows), strict=True)
        expected = {'raster_geomid': np.asarray(ids, np.int32), 'raster_depth': np.asarray(depths, np.float32)}
        _testing.assert_kernel_fields('raster', 'ray', actual, expected)
