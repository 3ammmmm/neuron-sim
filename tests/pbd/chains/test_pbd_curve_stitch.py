"""Analytic and dense material-coordinate checks for curve stitching, then every stitch output compared on NKI
and on compiled trn2 instruction simulation.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.chains.pbd_curve_stitch.reference import pbd_curve_stitch
from neuron_sim.pbd.chains.pbd_curve_stitch.reference import pbd_curve_stitch as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, samples, count=1):
    reference = np.array([[-2, 0, 0], [0, 0, 0], [0, 6, 0], [0, 0, -1],
                          [2, 0, 0], [2, 1, 0], [2, 1, 4]], dtype=dtype)
    rng = np.random.default_rng(5050)
    shape = (count, len(reference), 3)
    coordinate = np.tile(np.asarray(samples, dtype=dtype), (count, 1))
    return dict(timestep=0.5, position=rng.uniform(-1, 1, shape).astype(dtype),
                velocity=rng.uniform(-0.5, 0.5, shape).astype(dtype),
                acceleration=rng.uniform(-1, 1, shape).astype(dtype),
                inv_mass=rng.choice([0.5, 1, 2], shape[:2]).astype(dtype),
                reference_position=np.tile(reference, (count, 1, 1)),
                curve_a=np.array([0, 1, 2]), curve_b=np.array([3, 1, 4, 5, 6]),
                coordinate=coordinate, compliance=np.full_like(coordinate, 0.125),
                valid=np.ones(shape[:2], bool), constraint_valid=np.ones(coordinate.shape, bool),
                iterations=3, reverse=False)


def _reference_check(actual, expected):
    target = np.asarray(expected, dtype=np.float64)
    assert actual.shape == target.shape
    ratio = np.abs(actual - target) / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(target)))
    assert ratio.max(initial=0) <= 1


@pytest.mark.parametrize('softness, rounds', [(0, 1), (0.25, 1), (0.25, 5)])
def test_single(dtype, softness, rounds):
    data = _case(dtype, [0.25])
    data.update(curve_a=np.array([0, 1]), curve_b=np.array([4, 5, 6]), iterations=rounds)
    data['compliance'][:] = softness
    data['inv_mass'][0] = [1, 2, 1, 1, 1, 0, 4]
    data['position'][:] = 0
    data['position'][0, 0] = [2, -4, 1]
    data['position'][0, 5] = [-1, 1, 2]
    data['velocity'][:] = data['acceleration'][:] = 0
    result = pbd_curve_stitch(**data)
    np.testing.assert_array_equal(result.endpoints, [[[[0, 1], [5, 6]]]])
    np.testing.assert_array_equal(result.weights, [[[[0.75, 0.25], [0.9375, 0.0625]]]])
    response = 0.75**2 + 2 * 0.25**2 + 4 / 256
    change = -np.array([2.4375, -3.9375, -1.125]) / (response + 4 * softness)
    displacement = np.array([0.75, 0.5, 0, 0, 0, 0, -0.25])[:, None] * change
    _reference_check(result.response, [[response]])
    _reference_check(result.multiplier, change[None, None])
    _reference_check(result.position, data['position'] + displacement)
    _reference_check(result.velocity, 2 * displacement[None])


def _dense(data):
    start = data['position'].astype(float)
    mass = data['inv_mass'].astype(float)
    moving = mass > 0
    predicted = start.copy()
    predicted[moving] += (0.5 * data['velocity'][moving].astype(float)
                          + 0.25 * data['acceleration'][moving].astype(float))
    final = predicted.copy()
    shape = data['coordinate'].shape
    multiplier = np.zeros((*shape, 3))
    response = np.zeros(shape)
    anchor = np.zeros((*shape, 2, 3))
    endpoints = np.zeros((*shape, 2, 2), int)
    weights = np.zeros_like(endpoints, float)
    for env, points in enumerate(final):
        basis = np.zeros((shape[1], 2, len(points)))
        for row, sample in enumerate(data['coordinate'][env].astype(float)):
            if not data['constraint_valid'][env, row]:
                continue
            other = 1 - sample if data['reverse'] else sample
            for side, (curve, knots, distance) in enumerate(((data['curve_a'], [0, 2, 8], 8 * sample),
                                                            (data['curve_b'], [0, 1, 3, 4, 8], 8 * other))):
                end = next(index for index in range(1, len(knots)) if knots[index] >= distance)
                pair = curve[end - 1:end + 1]
                endpoints[env, row, side] = pair
                for node in curve:
                    basis[row, side, node] = np.interp(distance, knots, curve == node)
                weights[env, row, side] = basis[row, side, pair]
        jacobian = basis[:, 0] - basis[:, 1]
        transfer = np.diag(mass[env]) @ jacobian.T
        response[env] = np.diag(jacobian @ transfer)
        for _ in range(data['iterations']):
            for row in np.flatnonzero(response[env]):
                alpha = 4 * float(data['compliance'][env, row])
                rhs = -jacobian[row] @ points - alpha * multiplier[env, row]
                increment = np.linalg.solve(np.eye(3) * (response[env, row] + alpha), rhs)
                points += np.outer(transfer[:, row], increment)
                multiplier[env, row] += increment
        anchor[env] = basis @ points
    return predicted, final, 2 * (final - start), endpoints, weights, anchor, response, multiplier, response == 0


@pytest.mark.parametrize('count, rounds, reverse', [(1, 0, True), (7, 1, False), (7, 4, True), (129, 3, False)])
def test_dense(dtype, count, rounds, reverse):
    data = _case(dtype, [0, 0.1875, 0.25, 0.375, 0.625, 0.9, 1], count)
    data.update(iterations=rounds, reverse=reverse)
    data['inv_mass'][::3, 2] = 0
    data['constraint_valid'][1::4, 3] = False
    data['compliance'][:, ::3] = 0
    data['coordinate'][1::2, 4] = 0.75
    snapshots = {key: arr.copy() for key, arr in data.items() if isinstance(arr, np.ndarray)}
    expected = _dense(data)
    with np.errstate(all='raise'):
        result = pbd_curve_stitch(**data)
    for actual, target in zip(result, expected, strict=True):
        if target.dtype.kind == 'f':
            assert actual.dtype == dtype
            _reference_check(actual, target)
        else:
            np.testing.assert_array_equal(actual, target, strict=True)
    fixed = data['inv_mass'] == 0
    assert result.position[fixed].tobytes() == data['position'][fixed].tobytes()
    np.testing.assert_array_equal(result.velocity[fixed], 0)
    np.testing.assert_array_equal(result.multiplier[result.no_response], 0)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(data[key], snapshot, strict=True)


@pytest.mark.parametrize('reverse', [False, True])
def test_exchange(dtype, reverse):
    data = _case(dtype, [0.125, 0.1875, 0.5, 0.875], 7)
    data['reverse'] = reverse
    original = pbd_curve_stitch(**data)
    data['curve_a'], data['curve_b'] = data['curve_b'], data['curve_a']
    if reverse:
        data['coordinate'] = 1 - data['coordinate']
    swapped = pbd_curve_stitch(**data)
    _reference_check(swapped.position, original.position)
    _reference_check(swapped.velocity, original.velocity)
    _reference_check(swapped.multiplier, -original.multiplier)
    _reference_check(swapped.anchor, original.anchor[:, :, ::-1])
    _reference_check(swapped.response, original.response)
    np.testing.assert_array_equal(swapped.endpoints, original.endpoints[:, :, ::-1])


def test_shared_gradient(dtype):
    data = _case(dtype, [0.1875])
    data['inv_mass'][:] = 0
    data['inv_mass'][:, 1] = 2
    result = pbd_curve_stitch(**data)
    np.testing.assert_array_equal(result.weights, [[[[0.25, 0.75], [0.75, 0.25]]]])
    np.testing.assert_array_equal(result.response, 0)
    np.testing.assert_array_equal(result.no_response, True)
    np.testing.assert_array_equal(result.position, result.predicted_position)
    np.testing.assert_array_equal(result.multiplier, 0)
    data['coordinate'][:] = 0.125
    result = pbd_curve_stitch(**data)
    np.testing.assert_array_equal(result.response, 0.5)
    _reference_check(result.position[:, 1], result.predicted_position[:, 1] - result.multiplier[:, 0])


def test_unequal_lengths_reverse(dtype):
    data = _case(dtype, [0, 0.25, 1])
    data.update(curve_a=np.array([0, 1]), curve_b=np.array([4, 5, 6]), reverse=True)
    result = pbd_curve_stitch(**data)
    np.testing.assert_array_equal(result.endpoints[0, :, 1], [[5, 6], [5, 6], [4, 5]])
    np.testing.assert_array_equal(result.weights[0, :, 1], [[0, 1], [0.3125, 0.6875], [1, 0]])
    np.testing.assert_array_equal(result.weights[0, :, 0], [[1, 0], [0.75, 0.25], [0, 1]])


def test_zero_spans(dtype):
    data = _case(dtype, [0, 0.25, 1], 3)
    data['curve_a'] = np.array([3, 0, 1, 4, 2, 6])
    reference = data['reference_position']
    reference[:, [3, 4, 6]] = reference[:, [0, 1, 2]]
    reference[1, 0] = reference[1, 3] = [-6, 0, 0]
    reference[2] = 0
    with np.errstate(all='raise'):
        result = pbd_curve_stitch(**data)
    np.testing.assert_array_equal(result.endpoints[:2, :, 0], [[[0, 1], [0, 1], [4, 2]]] * 2)
    np.testing.assert_array_equal(result.weights[:2, 1, 0], [[0, 1], [0.5, 0.5]])
    np.testing.assert_array_equal(result.no_response[2], True)
    np.testing.assert_array_equal(result.position[2], result.predicted_position[2])
    np.testing.assert_array_equal(result.anchor[2], 0)


@pytest.mark.parametrize('mode', ['fixed', 'disabled', 'padding', 'empty'])
def test_reference_no_projection(dtype, mode):
    data = _case(dtype, [] if mode == 'empty' else [0.1875])
    if mode == 'fixed':
        data['inv_mass'][:] = 0
        data['position'][0, 1] = -0.0
    elif mode == 'disabled':
        data['constraint_valid'][:] = False
        data['coordinate'][:] = data['compliance'][:] = np.nan
    elif mode == 'padding':
        data['valid'][0, 0] = False
        data['position'][0, 0] = data['inv_mass'][0, 0] = np.nan
    with np.errstate(all='raise'):
        result = pbd_curve_stitch(**data)
    assert result.position.tobytes() == result.predicted_position.tobytes()
    np.testing.assert_array_equal(result.no_response, True)
    np.testing.assert_array_equal(result.multiplier, 0)
    np.testing.assert_array_equal(result.response, 0)
    if mode == 'fixed':
        assert result.position.tobytes() == data['position'].tobytes()
        np.testing.assert_array_equal(result.velocity, 0)
        _reference_check(result.anchor[0, 0, 0], [0.25 * float(value) for value in data['position'][0, 0]])
    else:
        np.testing.assert_array_equal(result.anchor, 0)
        np.testing.assert_array_equal(result.position[~data['valid']], 0)
        np.testing.assert_array_equal(result.velocity[~data['valid']], 0)


@pytest.mark.parametrize('field, value', [('iterations', -1), ('iterations', True), ('timestep', 0),
                                          ('curve_a', np.array([0, 7])), ('curve_b', np.array([1]))])
def test_bad_input(field, value):
    data = _case(np.float64, [0.5])
    data[field] = value
    with pytest.raises(ValueError):
        pbd_curve_stitch(**data)


@pytest.mark.parametrize('field, value', [('coordinate', -0.1), ('coordinate', 1.1), ('coordinate', np.nan),
                                          ('compliance', -1), ('compliance', np.inf), ('inv_mass', np.inf)])
def test_invalid_parameters(field, value):
    data = _case(np.float32, [0.5])
    data[field][0, 0] = value
    with pytest.raises(ValueError):
        pbd_curve_stitch(**data)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request):
    if request.param == 'nki':
        return None
    compiler = compiled.fresh()
    compile_graph = compiler._compile_bir_to_neff

    def with_stats(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_graph(graph, replace(options, neuronx_cc_args=args), inputs)

    compiler._compile_bir_to_neff = with_stats
    return compiler


def _build(data, group=1):
    from neuron_sim.pbd.chains.pbd_curve_stitch import kernel as stitch
    model = (data['position'].shape[1], data['coordinate'].shape[1], data['curve_a'], data['curve_b'],
             data['iterations'], data['reverse'])
    return stitch.build(model, G=group)


def _kernel_check(backend, folder, kernel, data):
    expected = reference(**data)
    assert kernel.writes == expected._fields
    assert 0 < kernel.sbuf_peak <= 212984
    count = len(data['position'])
    frame = SimpleNamespace(nenv=count, **data)
    frame.timestep = np.full(count, data['timestep'], np.float32)
    chunks = {name: [] for name in kernel.output_names}
    size = 128 * kernel.G
    for batch, args in enumerate(kernel.batches(frame)):
        if backend is None:
            outputs = kernel.simulate_batch(*args)
        else:
            directory = folder / str(batch)
            directory.mkdir(parents=True)
            path, outputs = backend.compile_trn2(kernel.function, *args, artifacts_dir=str(directory),
                                                 simulate_compiled=True)
            assert Path(path).stat().st_size > 0
            stats = resources(directory)
            assert stats['instructions']['DMA'] > 0
            assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
        for name, output in zip(kernel.output_names, outputs, strict=True):
            target = getattr(expected, name)
            assert output.dtype == (np.float32 if target.dtype.kind == 'f' else np.int32)
            assert output.shape[:2] == (128, kernel.G)
            chunks[name].append(output.reshape(size, *target.shape[1:])[:count - batch * size])
    actual = {}
    for name, target in expected._asdict().items():
        if name not in chunks:
            assert target.size == 0
            continue
        result = np.concatenate(chunks[name])
        actual[name] = result
        assert result.shape == target.shape
        if target.dtype.kind != 'f':
            np.testing.assert_array_equal(result, target)
            continue
        assert np.isfinite(result).all()
        error = np.abs(result.astype(np.float64) - target)
        bound = 16 * np.finfo(np.float32).eps * (np.abs(target.astype(np.float64)) + 1)
        ratio = (error / bound).max()
        assert ratio <= 1, (name, ratio, np.unravel_index((error / bound).argmax(), error.shape))
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for name in ('predicted_position', 'position', 'velocity'):
        assert actual[name][fixed].tobytes() == getattr(expected, name)[fixed].tobytes()
    for name in ('response', 'multiplier'):
        if name in actual:
            inactive_values = getattr(expected, name)[expected.no_response]
            assert actual[name][expected.no_response].tobytes() == inactive_values.tobytes()
    inactive = expected.no_response.all(axis=1)
    assert actual['position'][inactive].tobytes() == actual['predicted_position'][inactive].tobytes()
    return actual


@pytest.mark.parametrize('count, rounds, reverse', [(1, 0, True), (7, 1, False), (129, 3, True)])
def test_ordered_sweep(backend, tmp_path, count, rounds, reverse):
    data = _case(np.float32, [0, 0.1875, 0.25, 0.7, 1], count)
    data.update(iterations=rounds, reverse=reverse)
    data['inv_mass'][::3, 2] = 0
    data['constraint_valid'][1::4, 3] = False
    data['compliance'][:, ::3] = 0
    data['coordinate'][1::2, 2] = 0.45
    _kernel_check(backend, tmp_path, _build(data), data)


def test_shared_cancellation(backend, tmp_path):
    data = _case(np.float32, [0.1875, 0.125])
    data['inv_mass'][:] = 0
    data['inv_mass'][:, 1] = 2
    actual = _kernel_check(backend, tmp_path, _build(data), data)
    np.testing.assert_array_equal(actual['no_response'], [[1, 0]])


@pytest.mark.parametrize('mode', ['fixed', 'padding', 'disabled', 'empty'])
def test_kernel_no_projection(backend, tmp_path, mode):
    data = _case(np.float32, [] if mode == 'empty' else [0.1875], 7)
    if mode == 'fixed':
        data['inv_mass'][:] = 0
        data['position'][0, 1] = -0.0
    elif mode == 'padding':
        data['valid'][:, 0] = False
        data['position'][:, 0] = data['inv_mass'][:, 0] = np.nan
    elif mode == 'disabled':
        data['constraint_valid'][:] = False
        data['coordinate'][:] = data['compliance'][:] = np.nan
    _kernel_check(backend, tmp_path, _build(data), data)


def test_collapsed_and_zero_spans(backend, tmp_path):
    data = _case(np.float32, [0, 0.25, 1], 3)
    data['curve_a'] = np.array([3, 0, 1, 4, 2, 6])
    points = data['reference_position']
    points[:, [3, 4, 6]] = points[:, [0, 1, 2]]
    points[1, 0] = points[1, 3] = [-6, 0, 0]
    points[2] = 0
    _kernel_check(backend, tmp_path, _build(data), data)


def test_relaunch(backend, tmp_path):
    data = _case(np.float32, [0.1, 0.6], 7)
    data['curve_a'] = np.array([0, 1])
    data['curve_b'] = np.array([4, 5, 6])
    data['reverse'] = True
    kernel = _build(data, group=2)
    before = _kernel_check(backend, tmp_path / 'first', kernel, data)
    data['position'] *= -1
    data['coordinate'][:] = np.linspace(0, 1, 14).reshape(7, 2)
    data['compliance'][:, 1] *= 3
    data['constraint_valid'][::2, 0] = False
    data['reference_position'][:, 5, 2] = 0.25
    data['timestep'] = 0.375
    after = _kernel_check(backend, tmp_path / 'second', kernel, data)
    assert not np.array_equal(before['multiplier'], after['multiplier'])
