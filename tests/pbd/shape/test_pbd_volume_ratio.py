"""Run the same volume-ratio steps on NKI and compiler-simulated trn2.

Independent determinant derivatives and scalar XPBD replay.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_volume_ratio.reference import _joint_geometry, pbd_volume_ratio
from tests.support import compiled


def _kernel_case(mode, count):
    base = np.array([[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 1], [0, 0, -2], [1, 1, 1]], np.float32)
    position = np.tile(base, (count, 1, 1))
    endpoints = np.array([[0, 1, 2, 3], [0, 2, 1, 4], [1, 2, 3, 5]])
    membership = np.array([[[1, 0, 0], [1, 1, 0]]], bool)
    if mode in ('ordered', 'batch'):
        membership = np.array([[[1, 1, 0], [0, 1, 1]], [[0, 1, 0], [1, 0, 0]]], bool)
    shape = (count, len(membership))
    weights = np.ones(position.shape[:2], np.float32)
    ratio = np.ones((*shape, 2), np.float32)
    compliance = np.zeros(shape, np.float32)
    enabled = np.ones(shape, bool)
    valid = np.ones(weights.shape, bool)
    speed = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    iterations = 1
    if mode == 'split_denominator':
        weights[:] = [0, 0, 0, 1, 1, 0]
    elif mode == 'cancel':
        weights[:] = [0, 0, 0, 1, 0, 0]
        compliance.fill(.25)
    elif mode == 'degenerate':
        membership[0, 1, 0] = False
        position[:, 4, 2] = np.arange(count) - 2
        position[0] = 1
        weights[:] = [0, 0, 0, 0, 2, 0]
        ratio[:] = [2, 3]
        compliance.fill(.25)
        iterations = 3
    elif mode == 'masked':
        weights[0] = 0
        speed.fill(.125)
        valid[1, 4] = False
        enabled[2, 0] = False
        ratio[1:3] = np.nan
        compliance[2] = np.inf
        valid[3, 5] = False
    elif mode == 'empty':
        membership[0, 0] = False
    else:
        rng = np.random.default_rng(131)
        position += rng.uniform(-.12, .12, position.shape).astype(np.float32)
        speed[:] = rng.uniform(-.25, .25, speed.shape)
        acceleration[:] = rng.uniform(-.5, .5, speed.shape)
        weights[:] = rng.uniform(.1, 2, weights.shape)
        weights[:, 1] = 0
        ratio[:] = rng.uniform(.5, 2, ratio.shape)
        compliance[:] = rng.uniform(.05, .4, shape)
        enabled[1::4, 0] = False
        valid[2::5, 5] = False
        iterations = {'predict': 0, 'ordered': 3, 'batch': 2}[mode]
    return dict(timestep=.5, position=position, velocity=speed, acceleration=acceleration, inv_mass=weights,
                target_ratio=ratio, compliance=compliance, endpoints=endpoints, membership=membership,
                valid=valid, constraint_valid=enabled, iterations=iterations)


def _compiled(kernel, args, folder):
    folder.mkdir()
    compile_trn2 = compiled.namespace()['compile_trn2']
    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    size = Path(neff).stat().st_size
    stats = (folder / 'sg00' / 'instruction_stats.txt').read_text()
    assert size > 0 and 'TENSOR_TENSOR' in stats
    return outputs


def _compare(actual, expected, data):
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    inactive = (expected.multiplier == 0).all(axis=1)
    for name, result, reference in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == reference.shape and result.dtype == reference.dtype == np.float32
        exact = expected.multiplier == 0 if name == 'multiplier' else fixed | inactive[:, None]
        np.testing.assert_array_equal(result[exact].view(np.uint32), reference[exact].view(np.uint32), err_msg=name)
        error = np.abs(result.astype(np.float64) - reference)
        fraction = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(np.float64))))
        worst = tuple(map(int, np.unravel_index(fraction.argmax(), fraction.shape)))
        assert fraction.max() <= 1, (name, worst, fraction.max())


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
@pytest.mark.parametrize(('mode', 'count'), [('split_denominator', 1), ('cancel', 1), ('degenerate', 7),
                                            ('masked', 7), ('empty', 1), ('predict', 7), ('ordered', 7),
                                            ('batch', 129)])
def test_step(backend, mode, count, tmp_path, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.pbd.shape.pbd_volume_ratio.kernel import build

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    data = _kernel_case(mode, count)
    expected = pbd_volume_ratio(**data)
    kernel = build((data['timestep'], data['position'].shape[1], data['endpoints'], data['membership'],
                    data['iterations']))
    assert kernel.writes == expected._fields and 0 < kernel.sbuf_peak <= CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=count, **data))):
        outputs = (kernel.simulate_batch(*args) if backend == 'nki'
                   else _compiled(kernel, args, tmp_path / str(index)))
        for tile, reference in zip(outputs, expected, strict=True):
            assert tile.shape == (128, 1, reference.shape[1], 3 if reference.ndim == 3 else 1)
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    actual = [np.concatenate(parts)[:count].reshape(reference.shape)
              for parts, reference in zip(zip(*batches, strict=True), expected, strict=True)]
    _compare(actual, expected, data)
    if mode == 'split_denominator':
        wrong = np.full_like(expected.multiplier, 2 / (1 + 1 + 1))
        assert expected.multiplier.item() == 2
        with pytest.raises(AssertionError, match='multiplier'):
            _compare((*actual[:3], wrong), expected, data)
    elif mode == 'degenerate':
        assert actual[3][0, 0] == 0 and actual[1][2, 4, 2] != 0
    elif mode == 'batch':
        assert not np.array_equal(actual[1][0], actual[1][-1])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    points = np.array([[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 1], [0, 0, -2], [1, 1, 1]], dtype)
    position = np.tile(points, (count, 1, 1))
    return dict(timestep=dtype(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                valid=np.ones(position.shape[:2], bool), endpoints=np.array([[0, 1, 2, 3], [0, 2, 1, 4], [1, 2, 3, 5]]),
                membership=np.array([[[1, 0, 0], [0, 1, 0]]], bool), target_ratio=np.ones((count, 1, 2), dtype),
                compliance=np.zeros((count, 1), dtype), constraint_valid=np.ones((count, 1), bool), iterations=1)


def _check(actual, expected, dtype):
    assert actual.shape == expected.shape and actual.dtype == dtype
    error = np.abs(actual.astype(np.float64) - expected)
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
    assert np.all(error <= bound), np.max(error / bound)


def _derivatives(points, cells, sides, ratio):
    """Each determinant is affine in one coordinate, so a unit imaginary step is exact."""
    directions = np.eye(points.size).reshape(-1, *points.shape)
    probes = points + 1j * directions
    matrices = np.ones((points.size, len(cells), 4, 4), complex)
    matrices[..., 1:] = probes[:, cells]
    volumes = np.linalg.det(matrices) / 6
    coefficients = ratio[1] * sides[0] - ratio[0] * sides[1]
    values = volumes @ coefficients
    return values[0].real, values.imag.reshape(points.shape)


def _replay(data):
    step = float(data['timestep'])
    initial = data['position'].astype(float)
    predicted = np.zeros_like(initial)
    final = np.zeros_like(initial)
    recovered = np.zeros_like(initial)
    multipliers = np.zeros(data['compliance'].shape)
    cells = data['endpoints']
    for env, start in enumerate(initial):
        weights = data['inv_mass'][env].astype(float)
        valid = data['valid'][env]
        moving = valid & (weights > 0)
        predicted[env, valid] = start[valid]
        speed = data['velocity'][env].astype(float) + step * data['acceleration'][env].astype(float)
        predicted[env, moving] += step * speed[moving]
        current = final[env]
        current[:] = predicted[env]
        for _ in range(data['iterations']):
            for pair, sides in enumerate(data['membership']):
                if not data['constraint_valid'][env, pair] or not valid[cells[sides.any(axis=0)]].all():
                    continue
                ratio = data['target_ratio'][env, pair].astype(float)
                value, gradient = _derivatives(current, cells, sides, ratio)
                response = sum(weight * (deriv @ deriv) for weight, deriv in zip(weights, gradient, strict=True))
                if response == 0:
                    continue
                alpha = float(data['compliance'][env, pair]) / step**2
                delta = -(value + alpha * multipliers[env, pair]) / (response + alpha)
                multipliers[env, pair] += delta
                for node in np.flatnonzero(moving):
                    current[node] += weights[node] * delta * gradient[node]
        recovered[env, moving] = (current[moving] - start[moving]) / step
    return predicted, final, recovered, multipliers


@pytest.mark.parametrize('count,rounds', [(1, 1), (7, 0), (7, 5), (129, 3)])
def test_replay(dtype, count, rounds):
    data = _case(dtype, count)
    rng = np.random.default_rng(310)
    for name in ('velocity', 'acceleration'):
        data[name][:] = rng.uniform(-.25, .25, data[name].shape)
    data['inv_mass'][:] = rng.uniform(.25, 2, data['inv_mass'].shape)
    data['inv_mass'][::2, 0] = 0
    data['valid'][1::4, 5] = False
    data['membership'] = np.array([[[1, 1, 0], [0, 1, 1]], [[0, 1, 0], [1, 0, 0]]], bool)
    data['target_ratio'] = rng.uniform(.5, 2, (count, 2, 2)).astype(dtype)
    data['compliance'] = rng.uniform(.125, .5, (count, 2)).astype(dtype)
    data['constraint_valid'] = np.ones((count, 2), bool)
    data['constraint_valid'][2::5, 1] = False
    data['iterations'] = rounds
    saved = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    expected = _replay(data)
    result = pbd_volume_ratio(**data)
    for actual, reference in zip(result, expected, strict=True):
        _check(actual, reference, dtype)
    for key, value in saved.items():
        np.testing.assert_array_equal(data[key], value, strict=True)
    stationary = ~data['valid'] | (data['inv_mass'] == 0)
    np.testing.assert_array_equal(result.position[stationary], expected[0][stationary].astype(dtype), strict=True)
    np.testing.assert_array_equal(result.velocity[stationary], np.zeros_like(result.velocity[stationary]), strict=True)


@pytest.mark.parametrize('height', [-2, 0, 1])
def test_directional_derivatives(dtype, height):
    data = _case(dtype)
    points = data['position']
    points[0, 4, 2] = height
    cells = data['endpoints']
    sides = np.array([[True, True, False], [False, True, True]])
    ratio = np.array([[2, 3]], dtype)
    value, gradient = _joint_geometry(points, cells[sides[0]], cells[sides[1]], ratio)
    reference, derivative = _derivatives(points[0].astype(float), cells, sides, ratio[0].astype(float))
    _check(value, np.array([reference]), dtype)
    _check(gradient, derivative[None], dtype)


@pytest.mark.parametrize('shared_apex', [True, False])
def test_parallel_bases(dtype, shared_apex):
    data = _case(dtype)
    lower = data['position'][:, :4].copy()
    lower[:, :3, 2] = -1
    for name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid'):
        extra = lower if name == 'position' else data[name][:, :4]
        data[name] = np.concatenate([data[name], extra], axis=1)
    data['endpoints'][1] = [6, 7, 8, 3 if shared_apex else 9]
    data['inv_mass'].fill(0)
    data['inv_mass'][0, [3, 9]] = 1
    data['compliance'].fill(.5)
    expected = data['position'].copy()
    delta = 0 if shared_apex else .25
    expected[0, 3, 2] += delta
    expected[0, 9, 2] -= delta
    result = pbd_volume_ratio(**data)
    np.testing.assert_array_equal(result.position, expected, strict=True)
    np.testing.assert_array_equal(result.velocity, 2 * (expected - data['position']), strict=True)
    np.testing.assert_array_equal(result.multiplier, np.array([[delta]], dtype), strict=True)


def test_split_response_is_wrong(dtype):
    data = _case(dtype)
    data['membership'][0, 1] = [1, 1, 0]
    data['inv_mass'][0] = [0, 0, 0, 1, 1, 0]
    result = pbd_volume_ratio(**data)
    expected = data['position'].copy()
    expected[0, 4, 2] = 0
    np.testing.assert_array_equal(result.position, expected, strict=True)
    np.testing.assert_array_equal(result.multiplier, np.array([[2]], dtype), strict=True)
    split_multiplier = 2 / (1 + 1 + 1)
    assert result.multiplier.item() != split_multiplier


@pytest.mark.parametrize('mode', ['cancel', 'fixed', 'collapsed', 'empty', 'disabled', 'invalid'])
def test_no_response(dtype, mode):
    data = _case(dtype)
    data['iterations'] = 4
    data['compliance'].fill(.25)
    if mode == 'cancel':
        data['membership'][0, 1] = [1, 1, 0]
        data['inv_mass'][0] = [0, 0, 0, 1, 0, 0]
    elif mode == 'fixed':
        data['inv_mass'].fill(0)
        data['velocity'].fill(1)
    elif mode == 'collapsed':
        data['position'].fill(1)
    elif mode == 'empty':
        data['membership'][0, 0] = False
    elif mode == 'disabled':
        data['constraint_valid'].fill(False)
    else:
        data['valid'][0, 4] = False
    expected = data['position'].copy()
    expected[~data['valid']] = 0
    result = pbd_volume_ratio(**data)
    for actual in (result.predicted_position, result.position):
        np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(result.velocity, np.zeros_like(expected), strict=True)
    np.testing.assert_array_equal(result.multiplier, np.zeros_like(data['compliance']), strict=True)


@pytest.mark.parametrize('height', [0, 1, -2])
def test_fixed_base_compliant(dtype, height):
    data = _case(dtype)
    data['position'][0, 4, 2] = height
    data['inv_mass'][0] = [0, 0, 0, 0, 2, 0]
    data['target_ratio'][0, 0] = [2, 3]
    data['compliance'].fill(.25)
    data['iterations'] = 4
    result = pbd_volume_ratio(**data)
    change = -(3 + 2 * height) / (2 * 2**2 + 1)
    displacement = np.zeros(data['position'].shape)
    displacement[0, 4, 2] = 4 * change
    _check(result.multiplier, np.array([[change]]), dtype)
    _check(result.position, data['position'] + displacement, dtype)
    _check(result.velocity, 2 * displacement, dtype)
