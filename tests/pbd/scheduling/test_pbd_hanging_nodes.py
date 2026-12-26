"""Dense constraint-space reference and invariants for hanging nodes.

Exercise identical runtime bindings before and after trn2 compilation.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_hanging_nodes.reference import pbd_hanging_nodes
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_case(dtype, nenv=1, iterations=1):
    rng = np.random.default_rng(6803)
    shape = (nenv, 6, 3)
    rest = rng.uniform(-1, 1, shape).astype(dtype)
    weights = np.tile(np.array([[0.25, 0.75, 0], [0.5, 0.125, 0.375], [0.625, 0.375, 0]], dtype), (nenv, 1, 1))
    weights[1::2, 1] = [0.2, 0.3, 0.5]
    return dict(timestep=dtype(0.5), rest_position=rest, position=rest + rng.uniform(-0.5, 0.5, shape).astype(dtype),
                velocity=rng.uniform(-1, 1, shape).astype(dtype), acceleration=rng.uniform(-1, 1, shape).astype(dtype),
                inv_mass=np.tile(np.array([1, 2, 0.5, 1.5, 0.75, 3], dtype), (nenv, 1)),
                bindings=np.array([[3, 0, 1, -1], [4, 2, 1, 0], [5, 1, 2, -1]], np.int32), weights=weights,
                valid=np.ones(shape[:2], bool), constraint_valid=np.ones((nenv, 3), bool), iterations=iterations)


def _dense(timestep, position, velocity, acceleration, inv_mass, rest_position, weights,
           bindings, valid, constraint_valid, iterations):
    dt = float(timestep)
    start = position.astype(float)
    free = valid & (inv_mass > 0)
    predicted = np.where(valid[..., None], start, 0)
    predicted[free] += dt * (velocity[free].astype(float) + dt * acceleration[free].astype(float))
    final = predicted.copy()
    reaction = np.zeros((*constraint_valid.shape, bindings.shape[1], 3))
    correction = np.zeros_like(reaction)
    active = constraint_valid.copy()
    blocked = np.ones_like(active)
    for env, points in enumerate(predicted):
        matrix = np.zeros((len(bindings), len(points)))
        for row, binding in enumerate(bindings):
            indices = binding[binding != -1]
            if not active[env, row] or not valid[env, indices].all():
                active[env, row] = False
                continue
            matrix[row, indices[0]] = 1
            matrix[row, indices[1:]] = -weights[env, row, :len(indices) - 1]
        inverse = np.diag(np.where(valid[env], inv_mass[env], 0).astype(float))
        schur = matrix @ inverse @ matrix.T
        blocked[env] = schur.diagonal() == 0
        rhs = matrix @ np.where(valid[env, :, None], rest_position[env] - points, 0)
        multipliers = np.zeros_like(rhs)
        for _ in range(iterations):
            for row in np.flatnonzero(~blocked[env]):
                multipliers[row] += (rhs[row] - schur[row] @ multipliers) / schur[row, row]
        final[env] += inverse @ matrix.T @ multipliers
        for row, binding in enumerate(bindings):
            loads = np.outer(matrix[row], multipliers[row])
            used = binding != -1
            reaction[env, row, used] = loads[binding[used]]
            correction[env, row, used] = (inverse @ loads)[binding[used]]
    recovered = np.zeros_like(final)
    recovered[free] = (final[free] - start[free]) / dt
    return predicted, final, recovered, reaction, correction, active, blocked


def _check(data):
    snapshots = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        expected = _dense(**data)
        result = pbd_hanging_nodes(**data)
    for key, original in snapshots.items():
        np.testing.assert_array_equal(data[key], original, strict=True)
    dtype = data['position'].dtype
    for actual, target in zip(result[:5], expected[:5], strict=True):
        assert actual.dtype == dtype and actual.shape == target.shape
        ratio = np.abs(actual - target) / (16 * np.finfo(dtype).eps * (1 + np.abs(target)))
        assert ratio.max(initial=0) <= 1
    np.testing.assert_array_equal(result.active, expected[5], strict=True)
    np.testing.assert_array_equal(result.no_response, expected[6], strict=True)
    fixed = data['valid'] & (data['inv_mass'] == 0)
    assert result.position[fixed].tobytes() == data['position'][fixed].tobytes()
    np.testing.assert_array_equal(result.velocity[fixed | ~data['valid']], 0)
    np.testing.assert_array_equal(result.position[~data['valid']], 0)
    np.testing.assert_array_equal(result.reaction[result.no_response], 0)
    np.testing.assert_array_equal(result.correction[result.no_response], 0)
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 5])
def test_shared_nodes(dtype, nenv, iterations):
    data = _reference_case(dtype, nenv, iterations)
    data['inv_mass'][1::3, 1] = 0
    data['constraint_valid'][2::4, 0] = False
    result = _check(data)
    if not iterations:
        np.testing.assert_array_equal(result.position, result.predicted_position)
        np.testing.assert_array_equal(result.reaction, 0)


@pytest.mark.parametrize('fixed', [[], [0, 1, 2], [4], [0, 1, 2, 4]])
def test_face_balance(dtype, fixed):
    data = _reference_case(dtype)
    data['constraint_valid'][:] = [False, True, False]
    data['inv_mass'][:, fixed] = 0
    data['position'][:, fixed, 0] = -0.0
    result = _check(data)
    loads = result.reaction[0, 1].astype(float)
    assert np.all(np.abs(loads.sum(axis=0)) <= 16 * np.finfo(dtype).eps * (1 + np.abs(loads).sum(axis=0)))
    if len(fixed) == 4:
        np.testing.assert_array_equal(result.position, result.predicted_position)
    else:
        assert np.linalg.norm(loads[0]) > 0
        displacement = (result.position - data['rest_position'])[0].astype(float)
        target = data['weights'][0, 1] @ displacement[[2, 1, 0]]
        assert np.all(np.abs(displacement[4] - target) <= 16 * np.finfo(dtype).eps * (1 + np.abs(target)))


def test_affine_motion(dtype):
    data = _reference_case(dtype, iterations=4)
    rest = np.array([[0, 0, 0], [8, 0, 0], [0, 8, 8], [6, 0, 0], [1, 4, 4], [5, 3, 3]], dtype)
    data['rest_position'][0] = rest
    field = rest @ np.array([[1, -2, 3], [0, 1, 2], [-2, 1, 0]], dtype) / 4 + [1, 2, -1]
    data['position'][0] = rest + field
    data['velocity'][0] = field
    data['acceleration'].fill(0)
    result = _check(data)
    np.testing.assert_array_equal(result.position, result.predicted_position)
    np.testing.assert_array_equal(result.reaction, 0)


@pytest.mark.parametrize('weight', [0, 0.25, 1])
def test_edge_offset_and_zero_response(dtype, weight):
    data = _reference_case(dtype, 2)
    data['bindings'] = data['bindings'][:1, :3]
    data['weights'] = np.tile(np.array([weight, 1 - weight], dtype), (2, 1, 1))
    data['constraint_valid'] = np.ones((2, 1), bool)
    data['inv_mass'][1, [3, 1]] = 0
    result = _check(data)
    assert result.no_response[1, 0] == (weight == 0)
    if weight == 0:
        np.testing.assert_array_equal(result.position[1], result.predicted_position[1])


def test_reenable_continuous(dtype):
    data = _reference_case(dtype, 7, 3)
    for frame in range(5):
        data['constraint_valid'][:] = (np.arange(7)[:, None] + np.arange(3) + frame) % 3 != 1
        result = _check(data)
        data.update(position=result.position, velocity=result.velocity)


def test_padding(dtype):
    data = _reference_case(dtype, 7, 3)
    data['valid'][::2, 0] = False
    for key in ('position', 'rest_position', 'velocity', 'acceleration', 'inv_mass'):
        data[key][~data['valid']] = np.nan
    data['constraint_valid'][1::2, 0] = False
    data['weights'][1::2, 0] = np.nan
    _check(data)


@pytest.mark.parametrize('bad', [[-0.25, 0.5, 0.75], [0.2, 0.3, 0.4], [np.nan, 0, 1], [np.inf, 0, 0]])
def test_bad_weights_isolated(dtype, bad):
    data = _reference_case(dtype, 7, 4)
    data['constraint_valid'][2, 1] = False
    expected = _check(data)
    data['constraint_valid'][2, 1] = True
    data['weights'][2, 1] = bad
    _assert_isolated(data, expected)


def _assert_isolated(data, expected):
    with np.errstate(all='raise'):
        result = pbd_hanging_nodes(**data)
    for actual, clean in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, clean, strict=True)


@pytest.mark.parametrize('defect', ['padding', 'rest'])
def test_bad_edge_isolated(dtype, defect):
    data = _reference_case(dtype, 7, 3)
    data['constraint_valid'][1, 0] = False
    expected = _check(data)
    data['constraint_valid'][1, 0] = True
    if defect == 'padding':
        data['weights'][1, 0] = [0.25, 0.5, 0.25]
    else:
        data['rest_position'][1, 3, 0] = np.nan
    _assert_isolated(data, expected)


@pytest.mark.parametrize('bad', [[3, 0, 0, -1], [3, 3, 1, -1], [3, -1, 1, -1], [3, 0, 6, -1], [3, 0, 1, -2]])
def test_bad_indices_isolated(dtype, bad):
    data = _reference_case(dtype, 7, 3)
    data['constraint_valid'][:, 0] = False
    expected = _check(data)
    data['constraint_valid'][:, 0] = True
    data['bindings'][0] = bad
    _assert_isolated(data, expected)


def test_empty(dtype):
    data = _reference_case(dtype, 7, 2)
    data['bindings'] = data['bindings'][:0]
    data['weights'] = data['weights'][:, :0]
    data['constraint_valid'] = data['constraint_valid'][:, :0]
    result = _check(data)
    np.testing.assert_array_equal(result.position, result.predicted_position)


@pytest.mark.parametrize(('key', 'bad'), [('iterations', -1), ('iterations', True), ('timestep', 0),
                                          ('timestep', np.inf), ('bindings', np.zeros((3, 4)))])
def test_invalid_structure(key, bad):
    data = _reference_case(np.float32)
    data[key] = bad
    with pytest.raises(ValueError):
        pbd_hanging_nodes(**data)


def _kernel_case(nenv, bindings, iterations=1):
    rng = np.random.default_rng(168)
    bindings = np.asarray(bindings, np.int32)
    count, width = bindings.shape
    shape = (nenv, 5, 3)
    rest = rng.uniform(-1, 1, shape).astype(np.float32)
    weights = np.full((nenv, count, width - 1), .5, np.float32)
    if width == 4:
        weights[:] = [.25, .25, .5]
        weights[:, bindings[:, -1] == -1] = [.375, .625, 0]
    return dict(timestep=np.float32(.25), position=rest + rng.uniform(-.5, .5, shape).astype(np.float32),
                velocity=rng.uniform(-1, 1, shape).astype(np.float32),
                acceleration=rng.uniform(-1, 1, shape).astype(np.float32),
                inv_mass=rng.uniform(.25, 2, shape[:2]).astype(np.float32), rest_position=rest,
                weights=weights, bindings=bindings, valid=np.ones(shape[:2], bool),
                constraint_valid=np.ones((nenv, count), bool), iterations=iterations)


def _build(data):
    from neuron_sim.pbd.scheduling.pbd_hanging_nodes.kernel import build

    return build(data['position'].shape[1], *data['bindings'].shape, data['iterations'])


def _compare(data, result):
    ref = pbd_hanging_nodes(**data)
    expected = dict(predicted_position=ref.predicted_position, projected_position=ref.position,
                    recovered_velocity=ref.velocity, reaction=ref.reaction, correction=ref.correction,
                    multiplier=ref.reaction[:, :, 0], active=ref.active, no_response=ref.no_response)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for name, target in expected.items():
        if not target.size:
            assert name not in result
            continue
        actual = result[name].reshape(target.shape)
        result[name] = actual
        if target.dtype == bool:
            np.testing.assert_array_equal(actual, target.astype(np.int32), strict=True)
            continue
        assert actual.dtype == target.dtype == np.float32
        assert np.isfinite(actual).all()
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(target.astype(float)))
        ratio = np.abs(actual.astype(float) - target) / bound
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, actual[index], target[index])
        mask = ref.no_response if name in ('reaction', 'correction', 'multiplier') else fixed
        assert actual[mask].tobytes() == target[mask].tobytes(), name
    if ref.active.size:
        np.testing.assert_array_equal(result['multiplier'], result['reaction'][:, :, 0])
    return result


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        tools = compiled.namespace()

    launches = count()

    def execute(kernel, data):
        nenv = len(data['position'])
        state = SimpleNamespace(nenv=nenv, **data)
        state.timestep = np.broadcast_to(data['timestep'], (nenv, 3))
        state.bindings = np.broadcast_to(data['bindings'], (nenv, *data['bindings'].shape))
        batches = []
        for args in kernel.batches(state):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
                stats = tools['instruction_counts'](str(folder))
                assert sum(stats.values()) > 0
            assert all(tile.shape[:2] == (128, kernel.G) for tile in outputs)
            batches.append(outputs)
        assert len(batches) == (nenv + 127) // 128
        result = {name: np.concatenate(parts)[:nenv, 0] for name, parts in
                  zip(kernel.output_names, zip(*batches, strict=True), strict=True)}
        return _compare(data, result)

    return execute


def test_edge_support(run):
    data = _kernel_case(1, [[2, 0, 1]])
    data['inv_mass'][:] = [0, 0, 2, 0, 0]
    data['position'][:] = data['rest_position'][:] = 0
    data['position'][0, 0, 1] = -0.
    data['position'][0, 2] = [2, -4, 1]
    data['velocity'][:] = data['acceleration'][:] = 0
    result = run(_build(data), data)
    np.testing.assert_array_equal(result['multiplier'][0, 0], [-1, 2, -.5])
    np.testing.assert_array_equal(result['reaction'][0, 0, 1], [.5, -1, .25])
    np.testing.assert_array_equal(result['correction'][0, 0, 1:], 0)


def test_runtime_topology(run):
    data = _kernel_case(7, [[3, 0, 2, -1], [4, 1, 2, 3]], 2)
    kernel = _build(data)
    first = run(kernel, data)
    data.update(position=first['projected_position'], velocity=first['recovered_velocity'])
    data['bindings'][:] = [[1, 4, 2, 0], [2, 1, 4, -1]]
    data['weights'][:] = [[.125, .5, .375], [.75, .25, 0]]
    data['constraint_valid'][::2, 0] = False
    data['constraint_valid'][1::3, 1] = False
    second = run(kernel, data)
    assert second['active'][2].tolist() == [0, 1]


def test_ordered_commit(run):
    data = _kernel_case(1, [[3, 0, 1], [4, 3, 2]])
    data['position'][:] = data['rest_position'][:] = 0
    data['velocity'][:] = data['acceleration'][:] = 0
    data['inv_mass'][:] = [0, 0, 0, 1, .75]
    data['position'][0, 3:, 0] = [6, 4]
    result = run(_build(data), data)
    np.testing.assert_array_equal(result['multiplier'][0, :, 0], [-6, -4])
    np.testing.assert_array_equal(result['projected_position'][0, :, 0], [0, 0, 0, 2, 1])


def test_shared_tail(run):
    data = _kernel_case(129, [[4, 0, 1, 2], [3, 2, 4, -1]], 3)
    data['timestep'] = np.float32(.3)
    data['valid'][::7, 0] = False
    data['position'][~data['valid']] = np.nan
    data['inv_mass'][~data['valid']] = np.nan
    data['inv_mass'][1::3, 2] = 0
    data['constraint_valid'][2::4, 1] = False
    data['weights'][-1, 1] = [.1, .9, 0]
    result = run(_build(data), data)
    assert result['active'][-1].all() and not result['active'][0, 0]


def test_zero_response(run):
    data = _kernel_case(7, [[4, 0, 1, 2]])
    data['inv_mass'][:] = 0
    data['inv_mass'][1:, 1] = 1
    data['weights'][1, 0] = [.5, 0, .5]
    data['constraint_valid'][2] = False
    result = run(_build(data), data)
    np.testing.assert_array_equal(result['no_response'][:, 0], [1, 1, 1, 0, 0, 0, 0])
    assert np.any(result['reaction'][3, 0, 0])


def test_invalid_bindings(run):
    data = _kernel_case(1, [[0, 1, 2, 3], [0, 1, 2, 2], [1, -1, 0, 2], [5, 1, 2, -1],
                            [1, 1, 3, -1], [1, 2, 0, -2], [4, 2, 0, -1]])
    result = run(_build(data), data)
    np.testing.assert_array_equal(result['active'][0], [1, 0, 0, 0, 0, 0, 1])


def test_invalid_weights_and_rest(run):
    data = _kernel_case(11, [[4, 0, 1, -1], [2, 0, 1, 3]])
    eps = np.finfo(np.float32).eps
    data['weights'][:7, 0] = [[.25, .5, .25], [-.25, 1.25, 0], [np.nan, 1, 0], [0, np.inf, 0],
                              [.5, .5 + 2 * eps, 0], [.5, .5 + 3 * eps, 0], [.1, .2, 0]]
    data['weights'][4:6, 1, 2] += [3 * eps, 4 * eps]
    data['rest_position'][7:10, 4, 1] = [np.nan, np.inf, -np.inf]
    data['valid'][10, 3] = False
    result = run(_build(data), data)
    np.testing.assert_array_equal(result['active'][:, 0], [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1])


@pytest.mark.parametrize('bindings', [np.empty((0, 3), np.int32), [[1, 4, 3]]], ids=['empty', 'zero_sweeps'])
def test_prediction_only(run, bindings):
    data = _kernel_case(7, bindings, 0 if len(bindings) else 2)
    data['inv_mass'][:, 0] = 0
    result = run(_build(data), data)
    np.testing.assert_array_equal(result['projected_position'], result['predicted_position'])
