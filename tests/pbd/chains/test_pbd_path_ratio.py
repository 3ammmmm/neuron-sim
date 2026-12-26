"""Exercise physical batches through both NKI and trn2 compiler simulation.

Independent length differences, dense projections and exact cancellation cases.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.chains.pbd_path_ratio.reference import pbd_path_ratio as reference
from neuron_sim.pbd.chains.pbd_path_ratio.reference import _geometry, _segments, pbd_path_ratio
from tests.support import compiled


def _case(kind, nenv):
    rng = np.random.default_rng(139)
    first, second = [[0, 1]], [[0, 2]]
    rounds = 1
    shape = (nenv, 6, 3)
    position = np.zeros(shape, np.float32)
    position[:, :, 0] = [0, 2, 4, 4, 5, 6]
    velocity = np.zeros_like(position)
    acceleration = np.zeros_like(position)
    mass = np.tile(np.array([8, 1, 1, 0, 1, 1], np.float32), (nenv, 1))
    valid = np.ones(shape[:2], bool)
    if kind == 'repeated':
        first, second = [[0, 1, 0]], [[0, 2, 3]]
    if kind == 'self':
        first, second = [[0, 0, 1, 1]], [[2, 0, 0]]
    if kind == 'decimal':
        velocity[:, 1, 2] = .75
        acceleration[:, 0, 1] = -.25
        rounds = 2
    if kind == 'reverse':
        first, second = [[0, 1, 2, 0, 3]], [[3, 0, 2, 1, 0]]
        position[:] = rng.normal(size=shape)
        rounds = 2
    if kind in ('mixed', 'coupled', 'predict'):
        first, second = [[0, 1, 2, 1], [1, 3, 4, 0]], [[1, 3, 0], [5, 4, 3]]
        rounds = {'mixed': 1, 'coupled': 3, 'predict': 0}[kind]
        position[:] = rng.uniform(-1, 1, shape)
        velocity[:] = rng.uniform(-.25, .25, shape)
        acceleration[:] = rng.uniform(-.5, .5, shape)
        mass[:] = [0, 1, .5, 2, 1, .25]
        position[:, 0, 1] = -0.
        valid[1::5, 5] = False
        position[~valid] = np.nan
        mass[~valid] = np.nan
    ratio = np.ones((nenv, len(first)), np.float32)
    offset = np.zeros_like(ratio)
    compliance = np.zeros_like(ratio)
    enabled = np.ones(ratio.shape, bool)
    if kind == 'repeated':
        ratio[:] = 2
    if kind == 'decimal':
        compliance[:] = .125
        ratio[:] = -.5
    if kind == 'disabled':
        enabled[:] = False
        ratio[:] = offset[:] = compliance[:] = np.nan
    if kind == 'invalid':
        valid[:, 0] = False
        mass[:, 0] = np.nan
        offset[:] = np.nan
    if kind in ('reverse', 'collapsed', 'fixed'):
        compliance[:] = .25
        offset[:] = 1
        if kind == 'fixed':
            mass[:] = 0
        if kind == 'collapsed':
            position[:] = 2
    if len(first) == 2:
        ratio[:] = rng.uniform(.25, 1.75, ratio.shape)
        offset[:] = rng.uniform(-.5, .5, ratio.shape)
        compliance[:] = [.125, .375]
        enabled[2::4, 0] = False
        ratio[~enabled] = np.nan
        offset[~valid[:, 5], 1] = np.nan
        compliance[~enabled] = np.nan
    timestep = .3 if kind == 'decimal' else .5
    return dict(timestep=timestep, position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=mass, ratio=ratio, offset=offset, compliance=compliance, path_a=np.array(first),
                path_b=np.array(second), valid=valid, constraint_valid=enabled, iterations=rounds)


def _run(level, data, tmp_path):
    from neuron_sim.pbd.chains.pbd_path_ratio import kernel

    nenv, particles = data['valid'].shape
    model = (particles, data['path_a'], data['path_b'], data['iterations'])
    leaf = kernel.build(model)
    frame = SimpleNamespace(nenv=nenv, **data)
    frame.timestep = np.full((nenv, 3), data['timestep'], np.float32)
    assert leaf.sbuf_peak <= 212984
    batches = []
    for batch, args in enumerate(leaf.batches(frame)):
        if level == 'nki':
            result = leaf.simulate_batch(*args)
        else:
            compile_trn2 = compiled.namespace()['compile_trn2']
            folder = tmp_path / str(batch)
            folder.mkdir()
            neff, result = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        assert len(result) == 7
        for index, tile in enumerate(result):
            tail = (particles, 3) if index < 3 else (len(data['path_a']), 1)
            assert tile.shape == (128, 1, *tail)
            assert tile.dtype == (np.int32 if index == 6 else np.float32)
        batches.append(result)
    assert len(batches) == (nenv + 127) // 128
    arrays = [np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True)]
    return (*arrays[:3], *(field[..., 0] for field in arrays[3:]))


def _check(data, actual, kind):
    expected = reference(**data)
    active = data['constraint_valid'].copy()
    lengths = []
    for path in (data['path_a'], data['path_b']):
        active &= data['valid'][:, path].all(axis=2)
        delta = np.diff(expected.position[:, path], axis=2)
        lengths.append(np.hypot.reduce(delta, axis=-1).sum(axis=2))
    np.testing.assert_array_equal(actual[-1], active.astype(np.int32), strict=True)
    static = ~data['valid'] | (data['inv_mass'] == 0)
    for index, target in enumerate((*expected, *lengths)):
        result = actual[index]
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        if index < 3:
            assert result[static].tobytes() == target[static].tobytes()
        if index == 3:
            assert result[~active].tobytes() == target[~active].tobytes()
        if index < 4 and kind in ('reverse', 'fixed', 'collapsed', 'disabled', 'invalid'):
            assert result.tobytes() == target.tobytes()
        ref = target.astype(np.float64)
        error = np.abs(result - ref) / (16 * np.finfo(np.float32).eps * (np.abs(ref) + 1))
        worst = np.unravel_index(error.argmax(), error.shape)
        assert error.max() <= 1, (worst, result[worst], target[worst])
    if kind in ('shared', 'repeated', 'self'):
        np.testing.assert_array_equal(actual[1][0, :, 0], [0, 3, 3, 4, 5, 6])
        assert expected.multiplier.item() == (.5 if kind == 'repeated' else 1.)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('kind', 'nenv'), [('shared', 1), ('repeated', 1), ('reverse', 7), ('fixed', 7),
                                           ('decimal', 1), ('disabled', 7), ('invalid', 7), ('self', 1),
                                           ('collapsed', 1), ('predict', 7), ('mixed', 129), ('coupled', 7)])
def test_step(level, kind, nenv, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    data = _case(kind, nenv)
    _check(data, _run(level, data, tmp_path), kind)


@pytest.mark.simulator
def test_nki_empty_constraints():
    from neuron_sim.pbd.chains.pbd_path_ratio import kernel

    data = _case('mixed', 7)
    for name in ('path_a', 'path_b'):
        data[name] = data[name][:0]
    for name in ('ratio', 'offset', 'compliance', 'constraint_valid'):
        data[name] = data[name][:, :0]
    actual = kernel.pbd_path_ratio(**data)
    for result, target in zip(actual, reference(**data), strict=True):
        np.testing.assert_array_equal(result, target, strict=True)


def _length(points, path):
    return sum(np.linalg.norm(points[end] - points[start]) for start, end in zip(path[:-1], path[1:], strict=True))


@pytest.mark.parametrize('ratio', [0., .375, 1., 2., -1.25])
@pytest.mark.parametrize('reverse', [False, True])
def test_gradient(ratio, reverse):
    points = np.random.default_rng(39).normal(size=(6, 3))
    first = np.array([0, 2, 4, 2, 5])
    second = np.array([5, 2, 1, 0])[::-1 if reverse else 1]

    def measure(coords):
        return _length(coords, first) - ratio * _length(coords, second)

    value, gradient = _geometry(points[None], *_segments(first, second, np.array([ratio])))
    np.testing.assert_allclose(value[0], measure(points), rtol=2e-15, atol=2e-15)
    step = np.cbrt(np.finfo(float).eps)
    expected = np.empty_like(points)
    for index in np.ndindex(points.shape):
        delta = np.zeros_like(points)
        delta[index] = step
        expected[index] = (measure(points + delta) - measure(points - delta)) / (2 * step)
    np.testing.assert_allclose(gradient[0], expected, rtol=0, atol=1e-9)


def _dense(timestep, position, velocity, acceleration, inv_mass, ratio, offset, compliance,
           path_a, path_b, valid, constraint_valid, iterations):
    moving = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], position.astype(float), 0.)
    predicted[moving] += timestep * (velocity[moving].astype(float) + timestep * acceleration[moving].astype(float))
    final = predicted.copy()
    multipliers = np.zeros(ratio.shape)
    basis = np.eye(position.shape[1])
    for env, points in enumerate(final):
        mass = np.diag(np.repeat(inv_mass[env].astype(float), 3))
        for _ in range(iterations):
            for row, (first, second) in enumerate(zip(path_a, path_b, strict=True)):
                if not constraint_valid[env, row] or not valid[env, np.r_[first, second]].all():
                    continue
                jacobian = np.zeros_like(points)
                error = -float(offset[env, row])
                for path, factor in ((first, 1.), (second, -float(ratio[env, row]))):
                    incidence = np.diff(basis[path], axis=0)
                    segments = incidence @ points
                    lengths = np.linalg.norm(segments, axis=1)
                    error += factor * lengths.sum()
                    nonzero = lengths > 0
                    jacobian += factor * incidence[nonzero].T @ (segments[nonzero] / lengths[nonzero, None])
                direction = mass @ jacobian.ravel()
                response = jacobian.ravel() @ direction
                if response > 0:
                    alpha = float(compliance[env, row]) / timestep**2
                    change = -(error + alpha * multipliers[env, row]) / (response + alpha)
                    points[moving[env]] += (direction * change).reshape(points.shape)[moving[env]]
                    multipliers[env, row] += change
    recovered = np.zeros_like(final)
    recovered[moving] = (final[moving] - position[moving]) / timestep
    return predicted, final, recovered, multipliers


def _reference_case(dtype, count=1):
    rng = np.random.default_rng(9039)
    shape = (count, 6, 3)
    return dict(timestep=.5, position=rng.uniform(-1, 1, shape).astype(dtype),
                velocity=rng.uniform(-.25, .25, shape).astype(dtype),
                acceleration=rng.uniform(-.5, .5, shape).astype(dtype),
                inv_mass=np.tile(np.array([0, 1, .5, 2, 1, .25], dtype), (count, 1)),
                ratio=rng.uniform(.25, 1.75, (count, 2)).astype(dtype),
                offset=rng.uniform(-.5, .5, (count, 2)).astype(dtype),
                compliance=np.tile(np.array([.125, .375], dtype), (count, 1)),
                path_a=np.array([[0, 1, 2, 1], [2, 3, 4, 0]]), path_b=np.array([[1, 3, 0], [5, 4, 3]]),
                valid=np.ones(shape[:2], bool), constraint_valid=np.ones((count, 2), bool))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 5])
def test_dense(dtype, count, iterations):
    data = _reference_case(dtype, count)
    data['valid'][1::5, 5] = False
    data['constraint_valid'][2::4, 0] = False
    data['position'][:, 0, 1] = -0.
    for array in data.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    expected = _dense(**data, iterations=iterations)
    actual = pbd_path_ratio(**data, iterations=iterations)
    maximum = 0.
    for result, ref in zip(actual, expected, strict=True):
        assert result.dtype == dtype and result.shape == ref.shape
        relative = abs(result - ref) / (16 * np.finfo(dtype).eps * (1 + abs(ref)))
        assert np.max(relative) <= 1
        maximum = max(maximum, np.max(relative))
    static = ~data['valid'] | (data['inv_mass'] == 0)
    for result, ref in zip(actual[:3], expected[:3], strict=True):
        assert result[static].tobytes() == ref[static].astype(dtype).tobytes()
    inactive = ~data['constraint_valid'] | ~data['valid'][:, data['path_b']].all(axis=2)
    assert actual.multiplier[inactive].tobytes() == bytes(inactive.sum() * np.dtype(dtype).itemsize)


def _line(dtype):
    points = np.zeros((1, 4, 3), dtype)
    points[0, :, 0] = [0, 2, 4, 4]
    return dict(timestep=.5, position=points, velocity=np.zeros_like(points), acceleration=np.zeros_like(points),
                inv_mass=np.array([[8, 1, 1, 0]], dtype), ratio=np.ones((1, 1), dtype), offset=np.zeros((1, 1), dtype),
                compliance=np.zeros((1, 1), dtype), path_a=np.array([[0, 1]]), path_b=np.array([[0, 2]]),
                valid=np.ones((1, 4), bool), constraint_valid=np.ones((1, 1), bool))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('extra', ['none', 'coincident', 'repeat', 'shared'])
def test_shared_cancellation(dtype, extra):
    data = _line(dtype)
    if extra == 'coincident':
        data['path_b'] = np.array([[0, 2, 3]])
    elif extra == 'repeat':
        data['path_a'] = np.array([[0, 1, 0]])
        data['ratio'][:] = 2
    elif extra == 'shared':
        data['path_a'] = np.array([[3, 0, 1]])
        data['path_b'] = np.array([[2, 0, 3]])
    result = pbd_path_ratio(**data, iterations=1)
    expected = data['position'].copy()
    expected[0, 1:3, 0] = 3
    assert result.position.tobytes() == expected.tobytes()
    assert result.velocity.tobytes() == ((expected - data['position']) * 2).tobytes()
    assert result.multiplier.item() == (.5 if extra == 'repeat' else 1.)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['disabled', 'invalid', 'fixed', 'reverse', 'collapsed', 'empty'])
def test_no_response(dtype, mode):
    data = _line(dtype)
    data['offset'][:] = 1
    data['compliance'][:] = .25
    if mode == 'disabled':
        data['constraint_valid'][:] = False
        data['ratio'][:] = np.nan
    elif mode == 'invalid':
        data['valid'][0, 2] = False
        data['offset'][:] = np.nan
    elif mode == 'fixed':
        data['inv_mass'][:] = 0
    elif mode == 'reverse':
        data['position'][:] = np.random.default_rng(42).normal(size=(1, 4, 3))
        data['path_a'] = np.array([[0, 2, 1, 0, 3]])
        data['path_b'] = data['path_a'][:, ::-1]
    elif mode == 'collapsed':
        data['position'][:] = 2
    else:
        for key in ('path_a', 'path_b'):
            data[key] = data[key][:0]
        for key in ('ratio', 'offset', 'compliance', 'constraint_valid'):
            data[key] = data[key][:, :0]
    result = pbd_path_ratio(**data, iterations=4)
    expected = np.where(data['valid'][..., None], data['position'], 0)
    assert result.predicted_position.tobytes() == result.position.tobytes() == expected.tobytes()
    assert result.velocity.tobytes() == bytes(expected.nbytes)
    assert result.multiplier.tobytes() == bytes(data['offset'].nbytes)


@pytest.mark.parametrize(('field', 'bad'), [('iterations', True), ('iterations', -1), ('timestep', 0),
                                           ('path_a', np.array([[0, 4]])), ('path_b', np.array([[1]])),
                                           ('ratio', np.array([[np.inf]])), ('compliance', np.array([[-1.]]))])
def test_invalid_input(field, bad):
    data = _line(np.float64)
    data.update(iterations=1)
    data[field] = bad
    with pytest.raises(ValueError):
        pbd_path_ratio(**data)
