"""Pixel winners for the capsule occlusion bracket, from world-space C rays and the NumPy reference.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.render.core.raster import reference as raster
from tests.render.core.test_raster_setup import execute
from tests.render.core import test_raster_capsule_occlusion as reference

CASES = (
    ('sidewall', 8, 4.035, True, 'capsule'),
    ('endcap', 10, 4.075, True, 'capsule'),
    ('sidewall', 8, 4.030, True, 'plane'),
    ('endcap', 10, 4.070, True, 'plane'),
    ('miss', 15, 5., True, 'plane'),
    ('endcap', 10, 4.070, False, 'capsule'),
    ('miss', 15, 5., False, None),
)


def sample(case, transformed=False):
    surface, col, plane_depth, plane_hit, visible = case
    size = '0 0 .1' if plane_hit else '.1 .1 .1'
    plane = f'<geom name="plane" type="plane" pos="0 0 -{plane_depth}" size="{size}"/>'
    world = reference.CAMERA + plane + reference.CAPSULE
    if transformed:
        world = f'<body pos="1 -2 .5" euler="20 30 40">{reference.CAMERA}{reference.CAPSULE}{plane}</body>'
    mjm, _, model, data = reference.scene(world, np.float32)
    frame = SimpleNamespace(mjm=mjm, model=model, data=data)
    pixel = (0, 0, 7, col)
    origin, direction = reference.pixel_ray(frame, pixel)
    hits, distances = reference.candidates(frame, 0, origin, direction)
    capsule, plane = mjm.geom('capsule').id, mjm.geom('plane').id
    position, rotation = data.geom_xpos[0, capsule], data.geom_xmat[0, capsule]
    assert hits[capsule] == (surface != 'miss') and hits[plane] == plane_hit
    if hits[capsule]:
        local = rotation.T @ (origin - position + distances[capsule] * direction)
        seam = abs(local[2]) - model.geom_size[capsule, 1]
        assert (seam if surface == 'endcap' else -seam) > .2 * model.geom_size[capsule, 0]
    if hits.all():
        assert abs(distances[plane] - distances[capsule]) > .001
    winner = np.where(hits, distances, np.inf).argmin() if hits.any() else -1
    assert winner == (mjm.geom(visible).id if visible else -1)
    image = raster.run(model, data)
    assert image.raster_geomid[pixel] == winner
    inputs = origin, direction, position, rotation, plane if plane_hit else -1, distances[plane]
    return model, inputs, (winner, distances[winner] if winner >= 0 else -1., image.raster_depth[pixel])


@pytest.fixture(scope='module', params=(pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)))
def results(request, tmp_path_factory):
    from neuron_sim.render.core import raster_capsule_pixel as kernel
    from tests.support import kernel_contract_checks as _testing

    runs = []
    for count in (129, 7, 1):
        samples = [sample(case) for case in CASES] if count != 1 else [sample(CASES[1], transformed=True)]
        built = kernel.build(samples[0][0], (count + 127) // 128)
        args = []
        for index, (shape, dtype) in enumerate(zip(built.shapes, built.dtypes, strict=True)):
            values = np.asarray([entry[1][index] for entry in samples], dtype=dtype)
            args.append(values[np.arange(shape[0] * shape[1]) % len(samples)].reshape(shape))
        folder = tmp_path_factory.mktemp(request.param)
        if request.param == 'nki':
            with _testing.simulator_only():
                fields = execute(built, args, False, folder)
        else:
            fields = execute(built, args, True, folder)
        runs.append(([field.reshape(-1)[:count] for field in fields], [entry[2] for entry in samples]))
    return runs


@pytest.mark.parametrize('case', range(len(CASES) + 1), ids=(
    'sidewall-wins', 'endcap-wins', 'sidewall-behind', 'endcap-behind', 'capsule-miss',
    'no-prior', 'both-miss', 'transformed'))
def test_pixel(results, case):
    from tests.support import kernel_contract_checks as _testing

    transformed = case == len(CASES)
    for (geomid, depth), expected in results[2:] if transformed else results[:2]:
        index = 0 if transformed else case
        lanes = slice(index, None, len(expected))
        winner, c_depth, reference_depth = expected[index]
        actual = {'raster_geomid': geomid[lanes], 'raster_depth': depth[lanes]}
        assert geomid.dtype == np.int32
        for ref in (c_depth, reference_depth):
            want = {'raster_geomid': np.full_like(geomid[lanes], winner),
                    'raster_depth': np.full_like(depth[lanes], ref)}
            _testing.assert_kernel_fields('raster', 'ray', actual, want)
        if winner == -1:
            np.testing.assert_array_equal(depth[lanes], -1.)
