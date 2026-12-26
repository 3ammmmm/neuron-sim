"""Closed-cell determinants, coordinate differences and independent scalar replay, then the kernel.

The kernel cases run identical dynamic chamber batches through NKI and the trn2 compiler simulator.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_connected_chambers.reference import ConnectedChambersStep, pbd_connected_chambers
from tests.support import compiled
from tests.support.chip_probe import resources

CELLS = np.array([[0, 1, 2, 3], [0, 2, 1, 4], [1, 2, 3, 5]])
SIDES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, labels=(0, 0), count=1):
    vertices = [[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 1], [0, 0, -2], [3, 2, 1]]
    position = np.tile(np.array(vertices, dtype), (count, 1, 1))
    regions = len(labels)
    shape = (count, max(labels) + 1)
    return dict(timestep=dtype(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                valid=np.ones(position.shape[:2], bool), triangles=CELLS[:regions, SIDES].reshape(-1, 3),
                face_region=np.repeat(np.arange(regions), 4), region_group=np.array(labels),
                reference_volume=np.tile(np.array([1, 2, 2][:regions], dtype), (count, 1)),
                coefficient=np.tile(np.array([1.5, 2.5, 2][:regions], dtype), (count, 1)),
                external_pressure=np.full(shape, 2, dtype), compliance=np.full(shape, .125, dtype),
                constraint_valid=np.ones(shape, bool), iterations=1)


def _check(actual, expected, dtype):
    assert actual.shape == expected.shape and actual.dtype == dtype
    error = np.abs(actual.astype(float) - expected)
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
    assert np.all(error <= bound), np.max(error / bound)


def _volumes(points, cells):
    corners = points[..., cells, :]
    return np.linalg.det(corners[..., 1:, :] - corners[..., :1, :]) / 6


def _difference(points, cells):
    """Volume is affine in each individual coordinate, so a unit step is exact."""
    probes = np.eye(points.size).reshape(-1, *points.shape)
    differences = _volumes(points + probes, cells) - _volumes(points - probes, cells)
    return differences.sum(axis=1).reshape(points.shape) / 2


def _replay(data):
    initial = data['position'].astype(float)
    step = float(data['timestep'])
    weights = data['inv_mass'].astype(float)
    velocity = data['velocity'].astype(float) + step * data['acceleration'].astype(float)
    predicted = initial + np.where(weights[..., None] > 0, step * velocity, 0)
    final = predicted.copy()
    multiplier = np.zeros(data['compliance'].shape)
    target = np.zeros_like(multiplier)
    volume = np.zeros_like(multiplier)
    gradient = np.zeros((*volume.shape, *initial.shape[1:]))
    gas = data['reference_volume'].astype(float) * data['coefficient'].astype(float)
    region = np.zeros_like(gas)
    for env, points in enumerate(final):
        for sweep in range(data['iterations'] + 1):
            for group in range(volume.shape[1]):
                members = np.flatnonzero(data['region_group'] == group)
                cells = CELLS[members]
                current = _volumes(points, cells)
                joint = _difference(points, cells)
                target[env, group] = gas[env, members].sum() / data['external_pressure'][env, group]
                if sweep == data['iterations']:
                    volume[env, group] = current.sum()
                    region[env, members] = current
                    gradient[env, group] = joint
                    continue
                response = sum(mass * np.dot(row, row) for mass, row in zip(weights[env], joint, strict=True))
                if response == 0:
                    continue
                alpha = float(data['compliance'][env, group]) / step**2
                residual = current.sum() - target[env, group] + alpha * multiplier[env, group]
                delta = -residual / (response + alpha)
                multiplier[env, group] += delta
                for node, row in enumerate(joint):
                    points[node] += row * (weights[env, node] * delta)
    pressure = target * data['external_pressure'] / volume
    return predicted, final, (final - initial) / step, multiplier, region, volume, pressure, target, gradient


@pytest.mark.parametrize('labels,count,rounds', [((0, 0), 1, 0), ((0, 0), 7, 1), ((0, 0, 0), 129, 4),
                                                ((1, 0, 1), 7, 3), ((0, 1), 129, 2)])
def test_replay(dtype, labels, count, rounds):
    data = _case(dtype, labels, count)
    data['iterations'] = rounds
    rng = np.random.default_rng(410)
    for name in ('position', 'velocity', 'acceleration'):
        data[name] += rng.uniform(-.04, .04, data[name].shape).astype(dtype)
    data['inv_mass'][:] = rng.uniform(.3, 1.5, data['inv_mass'].shape)
    data['inv_mass'][::2, 1] = 0
    data['compliance'][:] = rng.uniform(0, .3, data['compliance'].shape)
    data['external_pressure'][:] = rng.uniform(1.8, 2.2, data['external_pressure'].shape)
    order = rng.permutation(len(data['triangles']))
    for name in ('triangles', 'face_region'):
        data[name] = data[name][order]
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = pbd_connected_chambers(**data)
    for actual, expected in zip(result[:-1], _replay(data), strict=True):
        _check(actual, expected, dtype)
    np.testing.assert_array_equal(result.group_valid, data['constraint_valid'], strict=True)
    fixed = data['inv_mass'] == 0
    np.testing.assert_array_equal(result.position[fixed], data['position'][fixed])
    np.testing.assert_array_equal(result.velocity[fixed], 0)


def test_shared_response(dtype):
    data = _case(dtype)
    data['inv_mass'][:] = 0
    data['inv_mass'][:, 1] = 1
    data['compliance'][:] = 0
    result = pbd_connected_chambers(**data)
    np.testing.assert_array_equal(result.multiplier, .25)
    np.testing.assert_array_equal(result.position[0, 1], [3.25, 0, 0])
    np.testing.assert_array_equal(result.velocity[0, 1], [.5, 0, 0])
    np.testing.assert_array_equal(result.gradient[0, 0, 1], [1, 0, 0])


def test_membrane_only_motion(dtype):
    data = _case(dtype)
    data['position'][0, 5] = [.75, .5, .125]
    data['triangles'] = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 5], [2, 1, 5], [1, 0, 5],
                                  [2, 1, 4], [0, 4, 1], [0, 2, 4], [0, 5, 2], [2, 5, 1], [1, 5, 0]])
    data['face_region'] = np.repeat([0, 1], 6)
    data['inv_mass'][:, :5] = 0
    data['velocity'][:, 5, 2] = .25
    data['iterations'] = 4
    result = pbd_connected_chambers(**data)
    np.testing.assert_array_equal(result.region_volume, [[.75, 2.25]])
    np.testing.assert_array_equal(result.group_volume, 3)
    np.testing.assert_array_equal(result.gradient[:, :, 5], 0)
    np.testing.assert_array_equal(result.multiplier, 0)
    np.testing.assert_array_equal(result.position, result.predicted_position)
    np.testing.assert_array_equal(result.velocity, data['velocity'])


def test_translation_and_exchange(dtype):
    data = _case(dtype, count=2)
    data['position'][1] += [256, -128, 32]
    data['velocity'][:] = [1, -2, .5]
    data['coefficient'][:] = [4, 1]
    data['iterations'] = 5
    result = pbd_connected_chambers(**data)
    np.testing.assert_array_equal(result.region_volume, [[1, 2], [1, 2]])
    np.testing.assert_array_equal(result.gradient[0], result.gradient[1])
    np.testing.assert_array_equal(result.pressure, 2)
    np.testing.assert_array_equal(result.target_volume, 3)
    np.testing.assert_array_equal(result.multiplier, 0)
    np.testing.assert_array_equal(result.velocity, data['velocity'])


def test_fixed(dtype):
    data = _case(dtype)
    data['inv_mass'][:] = 0
    data['velocity'][:] = 3
    result = pbd_connected_chambers(**data)
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.multiplier, 0)
    np.testing.assert_array_equal(result.group_valid, True)


def test_isolation(dtype):
    data = _case(dtype, (0, 2), 4)
    data['constraint_valid'][0, 0] = False
    data['coefficient'][0, 0] = np.nan
    data['valid'][1, 3] = False
    data['position'][1, 3] = np.nan
    data['position'][2:, 3, 2] = [-1, 0]
    data['inv_mass'][:, :3] = 0
    result = pbd_connected_chambers(**data)
    np.testing.assert_array_equal(result.group_valid, np.tile([False, False, True], (4, 1)))
    np.testing.assert_array_equal(result.pressure[:, :2], 0)
    np.testing.assert_array_equal(result.region_volume[:, 0], [0, 0, -1, 0])
    np.testing.assert_array_equal(result.multiplier[:, :2], 0)
    np.testing.assert_array_equal(result.position[1, 3], 0)
    np.testing.assert_array_equal(result.velocity[1, 3], 0)
    assert np.all(result.multiplier[:, 2] > 0)


def test_invalid_membrane_flag(dtype):
    data = _case(dtype, (0, 0, 1), 3)
    data['face_valid'] = np.ones((3, 12), bool)
    data['face_valid'][0, 3] = False
    data['face_valid'][1, 7] = False
    data['face_valid'][:, 8] = False
    result = pbd_connected_chambers(**data)
    np.testing.assert_array_equal(result.group_valid, [[False, False], [False, False], [True, False]])
    np.testing.assert_array_equal(result.multiplier[~result.group_valid], 0)
    np.testing.assert_array_equal(result.gradient[~result.group_valid], 0)
    np.testing.assert_array_equal(result.position[:2], data['position'][:2])
    assert result.multiplier[2, 0] > 0


@pytest.mark.parametrize('fault', ['open', 'duplicate', 'winding', 'wall', 'vertex', 'region', 'group', 'mask',
                                   'pressure', 'softness', 'rounds', 'step'])
def test_invalid_input(fault):
    data = _case(np.float64)
    faces = data['triangles']
    if fault == 'open':
        data['triangles'], data['face_region'] = faces[1:], data['face_region'][1:]
    elif fault == 'duplicate':
        faces[1] = faces[0]
    elif fault == 'winding':
        faces[0] = faces[0, ::-1]
    elif fault == 'wall':
        faces[4:] = faces[4:, ::-1]
    elif fault == 'vertex':
        faces[0, 0] = 6
    elif fault == 'region':
        data['face_region'][0] = -1
    elif fault == 'group':
        data['region_group'][0] = 1
    elif fault == 'mask':
        data['constraint_valid'] = np.ones((1, 1), int)
    elif fault == 'pressure':
        data['external_pressure'][:] = 0
    elif fault == 'softness':
        data['compliance'][:] = -.1
    elif fault == 'rounds':
        data['iterations'] = -1
    else:
        data['timestep'] = np.nan
    with pytest.raises(ValueError):
        pbd_connected_chambers(**data)


CASES = [('shared', 1, 2), ('switch', 7, 2), ('fixed', 7, 2), ('disabled', 7, 2),
         ('inverted', 7, 2), ('tail', 129, 2), ('diagnostics', 7, 0), ('chain', 7, 2)]


def _frame(case, count):
    rng = np.random.default_rng(141 + count)
    regions = 3 if case == 'chain' else 2
    points = np.array([[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 1], [0, 0, -2], [3, 2, 1]], np.float32)[:regions + 3]
    position = np.tile(points, (count, 1, 1))
    position += rng.uniform(-.08, .08, position.shape).astype(np.float32)
    shape = count, 2
    labels = np.zeros((count, regions), np.int32)
    if case != 'shared':
        labels[:, :2] = np.array([[0, 1], [1, 0], [1, 1], [0, 0]])[np.arange(count) % 4]
    weights = rng.uniform(.25, 2, position.shape[:2]).astype(np.float32)
    weights[::2, 1] = 0
    valid = np.ones_like(weights, bool)
    enabled = np.ones(shape, bool)
    face_valid = np.ones((count, 4 * regions), bool)
    external = rng.uniform(1.8, 2.2, shape).astype(np.float32)
    compliance = rng.uniform(.05, .25, shape).astype(np.float32)
    if case == 'fixed':
        weights[:] = 0
        weights[:, 0] = -0.
        position[:, 0, 1] = -0.
        compliance[:] = 0
    if case in ('disabled', 'tail'):
        valid[::4, 3] = False
        position[~valid] = np.nan
        weights[~valid] = np.nan
        face_valid[1::4, 7] = False
        enabled[2::4, 1] = False
        external[~enabled] = np.nan
        enabled[3::8] = False
    if case == 'inverted':
        position[:, 3, 2] = -1
    return SimpleNamespace(nenv=count, timestep=np.full((count, 3), .5, np.float32), original_position=position,
                           initial_velocity=rng.uniform(-.1, .1, position.shape).astype(np.float32),
                           acceleration=rng.uniform(-.2, .2, position.shape).astype(np.float32), inv_mass=weights,
                           reference_volume=np.tile(np.array([1, 2, 2][:regions], np.float32), (count, 1)),
                           coefficient=rng.uniform(1.5, 2.6, labels.shape).astype(np.float32),
                           external_pressure=external, compliance=compliance, region_group=labels, valid=valid,
                           constraint_valid=enabled, face_valid=face_valid)


def _reference(data, faces, regions, iterations):
    results = []
    for index, labels in enumerate(data.region_group):
        row = slice(index, index + 1)
        results.append(pbd_connected_chambers(
            data.timestep[index, 0], data.original_position[row], data.initial_velocity[row], data.acceleration[row],
            data.inv_mass[row], data.reference_volume[row], data.coefficient[row], data.external_pressure[row],
            data.compliance[row], faces, regions, labels, data.valid[row], data.constraint_valid[row], iterations,
            data.face_valid[row]))
    return ConnectedChambersStep(*(np.concatenate(parts) for parts in zip(*results, strict=True)))


def _run(kernel, data, level, folder):
    from nki import _config
    from neuron_sim.runtime.conv import CAPACITY

    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            tools = compiled.namespace()
            art = folder / str(batch)
            art.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(art),
                                                      simulate_compiled=True)
            assert '--target trn2' in (art / 'log-neuron-cc.txt').read_text()
            report = resources(art)
            assert neff and report['neff_bytes'] > 0
            assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
        assert all(tile.shape[:2] == (128, 1) for tile in outputs)
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    return [np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)]


@pytest.fixture(scope='module')
def kernels():
    from neuron_sim.pbd.shape.pbd_connected_chambers.kernel import build

    result = {}
    for size, steps in ((2, 0), (2, 2), (3, 2)):
        faces = CELLS[:size, SIDES].transpose(1, 0, 2).reshape(-1, 3)
        regions = np.tile(np.arange(size), 4)
        result[size, steps] = build((faces, regions, size + 3, 2, steps)), faces, regions
    return result


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count,iterations', CASES)
def test_chambers(kernels, level, case, count, iterations, tmp_path, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    data = _frame(case, count)
    kernel, faces, regions = kernels[data.region_group.shape[1], iterations]
    assert kernel.writes == ConnectedChambersStep._fields
    assert 0 < kernel.sbuf_peak <= CAPACITY
    outputs = _run(kernel, data, level, tmp_path)
    reference = _reference(data, faces, regions, iterations)
    fixed = ~data.valid | (data.inv_mass == 0)
    for name, physical, target in zip(kernel.writes, outputs, reference, strict=True):
        actual = physical.reshape(target.shape)
        if name == 'group_valid':
            np.testing.assert_array_equal(actual, target.astype(np.int32), strict=True)
            continue
        assert actual.dtype == target.dtype == np.float32
        assert np.isfinite(actual).all() and np.isfinite(target).all()
        if name in ('predicted_position', 'position', 'velocity'):
            np.testing.assert_array_equal(actual[fixed].view(np.uint32), target[fixed].view(np.uint32))
        if name == 'position':
            unchanged = (reference.multiplier == 0).all(axis=1)
            np.testing.assert_array_equal(actual[unchanged].view(np.uint32), target[unchanged].view(np.uint32))
        if name == 'multiplier':
            inactive = target == 0
            np.testing.assert_array_equal(actual[inactive].view(np.uint32), target[inactive].view(np.uint32))
        expected = target.astype(np.float64)
        error = np.abs(actual - expected)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected))
        ratio = (error / bound).max()
        assert ratio <= 1, (name, ratio, np.unravel_index((error / bound).argmax(), target.shape))
