"""Check camera-local bins and env-major frame assembly against isolated cameras."""

from itertools import count

import numpy as np
import pytest

from neuron_sim.render.core.raster_setup import reference as setup
from neuron_sim.render.core.raster import reference as numpy_ref
from tests.render.core.test_raster_bucket_chain import capture, check_slots, ordered
from tests.render.core.test_raster_setup import execute
from tests.render.core.test_raster import OUTPUTS, scene

CAMERAS = {
    'L': '<camera name="L" pos="-2 0 4.2" resolution="28 16" fovy="60"/>',
    'R': '<camera name="R" pos="2 .13 4.7" resolution="28 16" fovy="54"/>',
}
PLANES = '''
    <geom type="plane" pos=".07 .09 .21" size="2.62 1.23 .1" rgba=".2 .3 .8 1"/>
    <geom type="plane" pos="-4 .29 .74" size=".64 .81 .1" rgba=".9 .2 .1 1"/>
    <geom type="plane" pos="4 -.36 1.02" size=".71 .56 .1" rgba=".1 .9 .2 1"/>
    <geom type="plane" pos="-1.58 .07 1.45" size=".78 .63 .1" rgba=".8 .7 .1 1"/>
'''
PHASES = ('front', 'swap', 'behind', 'partial', 'empty_left', 'clipped_right', 'empty_right', 'return')
EPS = 16 * np.finfo(np.float32).eps


def inputs(order, nenv):
    world = ''.join(CAMERAS[name] for name in order) + PLANES
    _, _, model, data = scene(world, np.float32, nenv)
    positions = np.repeat(data.geom_xpos[:1], len(PHASES), axis=0)
    positions[1, [1, 2], 0] = [4, -4]
    positions[1, 3] = [2.39, .21, 1.57]
    positions[2, 3, 2] = -.73
    positions[3, 3] = [-4.81, -.19, 1.45]
    positions[4, :, 0] += 7.4
    positions[5, :, 0] -= 7.4
    positions[6, :, 0] -= 9.8
    positions[7, 3] = [.13, -.27, 1.23]
    env = np.arange(nenv)
    phase = (env + env // 64) % len(PHASES)
    return model, data.replace(geom_xpos=positions[phase])


def run(order, compiled, folder):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.raster import kernel as raster

    model, data = inputs(order, len(PHASES))
    buckets = capture(model, data, compiled, folder)
    kernel = raster.build(model)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    if compiled:
        launches = count()
        image = kernel.render(data, lambda *args: execute(kernel, args, True, folder / f'image{next(launches)}'))
    else:
        with _testing.simulator_only():
            image = kernel.simulate(data)
    np.testing.assert_array_equal(image.flags, data.flags)
    np.testing.assert_array_equal(image.overflow_count, data.overflow_count)
    return model, data, buckets, image


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def compiled(request):
    return request.param == 'trn2'


@pytest.fixture(scope='module')
def runs(compiled, tmp_path_factory):
    return {order: run(order, compiled, tmp_path_factory.mktemp(order)) for order in ('L', 'R', 'LR', 'RL')}


def analytic(model, data):
    rows, cols = np.indices((16, 28)) + .5
    pitch = 2 * np.tan(np.deg2rad(model.cam_fovy.astype(float)) / 2) / 16
    rays = np.stack((cols - 14, 8 - rows), axis=-1) * pitch[:, None, None, None]
    eyes = data.cam_xpos.astype(float)
    centers = data.geom_xpos.astype(float)
    depth = eyes[:, :, None, 2] - centers[:, None, :, 2]
    assert np.all(depth > 0) and np.all(np.diff(np.sort(depth, axis=-1)) > EPS)
    points = eyes[:, :, None, None, None, :2] + rays[None, ..., None, :] * depth[:, :, None, None, :, None]
    margin = model.geom_size[:, :2] - abs(points - centers[:, None, None, None, :, :2])
    assert np.all(abs(margin.min(axis=-1)) > EPS)
    distances = np.where((margin > 0).all(axis=-1), depth[:, :, None, None], np.inf)
    nearest = distances.min(axis=-1)
    hit = np.isfinite(nearest)
    ids = np.where(hit, distances.argmin(axis=-1), -1).astype(np.int32)
    return dict(raster_geomid=ids, raster_depth=np.where(hit, nearest, -1).astype(np.float32),
                raster_rgb=np.where(hit[..., None], model.geom_rgba[ids, :3], 0),
                raster_normal=hit[..., None] * np.array([0, 0, 1], np.float32))


def fields(image):
    return {name: getattr(image, name) for name in OUTPUTS}


def check_frame(got, want):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields('raster', '*', got, want)
    miss = want['raster_geomid'] == -1
    for name in ('raster_depth', 'raster_rgb', 'raster_normal'):
        np.testing.assert_array_equal(got[name][miss], -1 if name == 'raster_depth' else 0)


def check_buckets(buckets, expected):
    check_slots(buckets, expected[0])
    live = expected[0] >= 0
    np.testing.assert_array_equal(buckets[1][live], expected[1][live], err_msg='camera-local coefficients')


def check_setup(model, data, buckets):
    ids, local, _, _ = buckets
    check_slots(buckets, ordered(model, data))
    env, cam, tile, slot = np.nonzero(ids >= 0)
    vertices = setup.transform(model, data).tri_vert.astype(float)
    inverse = np.linalg.inv(vertices[env, cam, ids[env, cam, tile, slot]].transpose(0, 2, 1))
    pitch = 2 * np.tan(np.deg2rad(model.cam_fovy[cam].astype(float)) / 2) / 16
    basis = np.zeros_like(inverse)
    basis[:, 0, 0], basis[:, 1, 1], basis[:, 2, 2] = pitch, -pitch, -1
    basis[:, 0, 2] = (16 * (tile % 2) - 14) * pitch
    basis[:, 1, 2] = (8 - 8 * (tile // 2)) * pitch
    edges = inverse @ basis
    expected = np.concatenate((edges, edges.sum(axis=1, keepdims=True)), axis=1)
    ratio = abs(local[ids >= 0].reshape(expected.shape) - expected) / (1 + abs(expected))
    assert ratio.max() <= EPS


@pytest.mark.parametrize('order', ['L', 'R', 'LR', 'RL'])
def test_independent_reference(runs, order):
    model, data, buckets, image = runs[order]
    check_setup(model, data, buckets)
    check_frame(fields(image), fields(numpy_ref.run(model, data)))
    expected = analytic(model, data)
    check_frame(fields(image), expected)


@pytest.mark.parametrize('nenv', [1, 129])
def test_setup_batches(compiled, tmp_path, nenv):
    model, data = inputs('RL', nenv)
    check_setup(model, data, capture(model, data, compiled, tmp_path))


@pytest.mark.parametrize('order', ['LR', 'RL'])
@pytest.mark.parametrize('phase', PHASES)
def test_frame_order(runs, phase, order):
    env = PHASES.index(phase)
    _, _, buckets, image = runs[order]
    isolated = [runs[name] for name in order]
    expected = tuple(np.concatenate(parts, axis=1)[env] for parts in zip(*(item[2] for item in isolated), strict=True))
    check_buckets(tuple(field[env] for field in buckets), expected)
    want = {name: np.concatenate([getattr(item[3], name)[env] for item in isolated]) for name in OUTPUTS}
    got = {name: field.reshape(-1, *field.shape[2:])[2 * env:2 * env + 2] for name, field in fields(image).items()}
    check_frame(got, want)


def test_visibility_changes(runs):
    _, _, buckets, image = runs['LR']
    left, right = image.raster_geomid.transpose(1, 0, 2, 3)
    for env, pair in enumerate(((1, 2), (2, 1))):
        for camera, frame in enumerate((left[env], right[env])):
            assert 0 in frame and pair[camera] in frame and pair[1 - camera] not in frame
    assert np.all(left[0, 7:9, 15:17] == 3) and np.all(left[2, 7:9, 15:17] == 0)
    assert np.any(left[3, :, 0] == 3) and 3 not in right[3]
    assert buckets[3][5, 1].any() and np.all(right[5] == -1)
    for env, cam in ((4, 0), (6, 1)):
        assert not buckets[3][env, cam].any() and buckets[3][env, 1 - cam].any()
        assert np.all(image.raster_geomid[env, cam] == -1) and np.any(image.raster_geomid[env, 1 - cam] >= 0)
    assert 3 in left[7] and 3 in right[7]
    shared = set(buckets[0][0, 0].flat) & set(buckets[0][0, 1].flat)
    assert shared & {0, 1}


def test_reject_swapped_buckets(runs):
    original = runs['LR'][2]
    swapped = tuple(field[:, ::-1] for field in original)
    with pytest.raises(AssertionError):
        check_buckets(swapped, original)
    with pytest.raises(AssertionError, match='camera-local coefficients'):
        check_buckets((original[0], swapped[1], *original[2:]), original)


def test_reject_reused_depth(runs):
    model, data, _, image = runs['RL']
    depth = image.raster_depth.copy()
    common = (image.raster_geomid[0] == 0).all(axis=0)
    assert common.any()
    depth[0, 1, common] = depth[0, 0, common]
    with pytest.raises(AssertionError, match='raster_depth'):
        check_frame(fields(image.replace(raster_depth=depth)), analytic(model, data))
