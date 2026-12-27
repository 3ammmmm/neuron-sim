"""Analytic distance pairs and an independent dense impulse-space iteration.

Run the same dynamic frames through NKI and compiled trn2 simulation.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_velocity_tangent.reference import pbd_velocity_tangent
from neuron_sim.pbd.core.pbd_velocity_tangent.reference import pbd_velocity_tangent as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _pair(dtype):
    return dict(position=np.array([[[2, 1, -1], [5, 5, -1]]], dtype),
                velocity=np.array([[[1, -1, 2], [4, 3, 5]]], dtype),
                inv_mass=np.array([[1, 0.25]], dtype), endpoints=np.array([[0, 1]]),
                valid=np.ones((1, 2), bool), constraint_valid=np.ones((1, 1), bool),
                length_rate=np.zeros((1, 1), dtype), side=np.zeros((1, 1), np.int8), iterations=1)


def _run(data):
    before = {key: value.tobytes() for key, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_velocity_tangent(**data)
    for key, original in before.items():
        assert data[key].tobytes() == original, key
    assert result.valid.dtype == np.bool_
    assert result.velocity.shape == data['velocity'].shape
    for field in (result.impulse, result.residual, result.valid):
        assert field.shape == data['side'].shape
    for field in (result.velocity, result.impulse, result.residual):
        assert field.dtype == data['position'].dtype
        assert np.isfinite(field).all()
    return result


def _reference_check(actual, expected, terms=None, rounds=1):
    scale = np.abs(expected) if terms is None else terms
    bound = 16 * np.finfo(actual.dtype).eps * max(rounds, 1) * (1 + scale)
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1


@pytest.mark.parametrize('side,target,amount', [
    (0, 0, -4), (0, -2.5, -6), (0, 7.5, 2), (1, 2.5, -2), (-1, 7.5, 2),
    (1, 7.5, 0), (-1, 2.5, 0), (1, 5, 0), (-1, 5, 0),
])
def test_pair(dtype, side, target, amount):
    data = _pair(dtype)
    data['side'][:] = side
    data['length_rate'][:] = target
    result = _run(data)
    assert result.valid.item()
    assert result.impulse.item() == amount
    change = np.array([[-1.], [0.25]]) * amount * np.array([0.6, 0.8, 0.])
    _reference_check(result.velocity[0], data['velocity'][0].astype(float) + change)
    _reference_check(result.residual, np.zeros((1, 1)))
    if not amount:
        assert result.velocity.tobytes() == data['velocity'].tobytes()


@pytest.mark.parametrize('motion', ['translation', 'tangent', 'zero', 'coincident', 'disabled', 'fixed', 'invalid'])
def test_no_response(dtype, motion):
    data = _pair(dtype)
    data['iterations'] = 4
    if motion == 'translation':
        data['velocity'][:] = [-0., 3, -1]
    elif motion == 'tangent':
        data['velocity'][0, 1] = [-3, 2, -7]
    elif motion == 'zero':
        data['velocity'][:] = 0
    elif motion == 'coincident':
        data['position'][:] = 1
    elif motion == 'disabled':
        data['constraint_valid'][:] = False
        data['length_rate'][:] = np.nan
    elif motion == 'fixed':
        data['inv_mass'][:] = 0
    else:
        data['valid'][0, 1] = False
        for key in ('position', 'velocity', 'inv_mass'):
            data[key][0, 1] = np.nan
    expected = data['velocity'].copy()
    expected[~data['valid'] | (data['inv_mass'] == 0)] = 0
    result = _run(data)
    assert result.valid.item() == (motion in ('translation', 'tangent', 'zero'))
    assert result.velocity.tobytes() == expected.tobytes()
    assert result.impulse.item() == result.residual.item() == 0


def test_fixed_end_contraction(dtype):
    data = _pair(dtype)
    data['inv_mass'][0, 0] = 0
    data['velocity'][0, 1] = [0, 0, 3]
    data['length_rate'][:] = -5
    result = _run(data)
    assert result.valid.item()
    assert result.impulse.item() == -20
    assert result.residual.item() == 0
    assert result.velocity.tobytes() == np.array([[[0, 0, 0], [-3, -4, 3]]], dtype).tobytes()


@pytest.mark.parametrize('rounds,speed,impulse,residual', [
    (0, [0, 0, 4], [0, 0], [0, 4]), (1, [0, 2, 2], [0, -2], [2, 0]),
    (2, [1, 1.5, 1.5], [-1, -2.5], [0.5, 0]),
])
def test_reference_shared_chain(dtype, rounds, speed, impulse, residual):
    position = np.zeros((1, 3, 3), dtype)
    position[0, :, 0] = [0, 1, 2]
    velocity = np.zeros_like(position)
    velocity[0, 2, 0] = 4
    result = _run(dict(position=position, velocity=velocity, inv_mass=np.ones((1, 3), dtype),
                       valid=np.ones((1, 3), bool), endpoints=np.array([[0, 1], [1, 2]]),
                       constraint_valid=np.ones((1, 2), bool), length_rate=np.zeros((1, 2), dtype),
                       side=np.array([[1, 0]]), iterations=rounds))
    np.testing.assert_array_equal(result.velocity[0, :, 0], speed)
    np.testing.assert_array_equal(result.velocity[..., 1:], 0)
    np.testing.assert_array_equal(result.impulse[0], impulse)
    np.testing.assert_array_equal(result.residual[0], residual)
    assert result.valid.all()


def _dense(data, env):
    points = data['position'][env].astype(float)
    valid = data['valid'][env]
    weights = np.repeat(data['inv_mass'][env].astype(float) * valid, 3)
    initial = data['velocity'][env].astype(float).ravel()
    initial[weights == 0] = 0
    pairs = data['endpoints']
    incidence = np.eye(len(points))[pairs[:, 1]] - np.eye(len(points))[pairs[:, 0]]
    edges = incidence @ points
    lengths = np.linalg.norm(edges, axis=1)
    active = data['constraint_valid'][env] & valid[pairs].all(axis=1) & (lengths > 0)
    normal = edges / np.where(active, lengths, 1)[:, None]
    jac = (incidence[:, :, None] * normal[:, None, :]).reshape(len(pairs), -1)
    response = np.diag(weights) @ jac.T
    matrix = jac @ response
    active &= matrix.diagonal() > 0
    target = data['length_rate'][env].astype(float)
    rhs = target - jac @ initial
    side = data['side'][env]
    impulse = np.zeros(len(pairs))
    terms = np.zeros_like(impulse)
    for _ in range(data['iterations']):
        for row in np.flatnonzero(active):
            step = (rhs[row] - matrix[row] @ impulse) / matrix[row, row]
            if side[row] * step <= 0:
                impulse[row] += step
                terms[row] += abs(step)
    final = initial + response @ impulse
    residual = jac @ final - target
    residual[~active | (side * residual < 0)] = 0
    return (active, final, impulse, residual, abs(initial) + abs(response) @ terms,
            terms, abs(jac) @ abs(final) + abs(target))


@pytest.mark.parametrize('count,rounds', [(1, 1), (7, 3), (129, 1), (129, 5)])
def test_dense_network(dtype, count, rounds):
    rng = np.random.default_rng(76)
    pairs = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [1, 4], [4, 2], [2, 5], [5, 0]])
    shape = (count, len(pairs))
    data = dict(position=rng.normal(size=(count, 6, 3)).astype(dtype),
                velocity=rng.normal(size=(count, 6, 3)).astype(dtype),
                inv_mass=rng.uniform(0.5, 2, (count, 6)).astype(dtype), endpoints=pairs,
                valid=rng.random((count, 6)) > 0.08, constraint_valid=rng.random(shape) > 0.1,
                length_rate=rng.normal(size=shape).astype(dtype), side=rng.integers(-1, 2, shape), iterations=rounds)
    data['inv_mass'][1::3, 1] = 0
    data['valid'][0] = True
    data['constraint_valid'][0] = True
    expected = [np.stack(values) for values in zip(*(_dense(data, env) for env in range(count)), strict=True)]
    active, speed, impulse, residual, speed_terms, impulse_terms, residual_terms = expected
    result = _run(data)
    np.testing.assert_array_equal(result.valid, active)
    _reference_check(result.velocity.reshape(count, -1), speed, speed_terms, rounds)
    _reference_check(result.impulse, impulse, impulse_terms, rounds)
    _reference_check(result.residual, residual, residual_terms, rounds)
    frozen = ~data['valid'] | (data['inv_mass'] == 0)
    assert result.velocity[frozen].tobytes() == np.zeros_like(result.velocity[frozen]).tobytes()
    for field in (result.impulse, result.residual):
        np.testing.assert_array_equal(field[~active], 0)


def test_empty(dtype):
    data = _pair(dtype)
    data['endpoints'] = data['endpoints'][:0]
    for key in ('side', 'length_rate', 'constraint_valid'):
        data[key] = data[key][:, :0]
    assert _run(data).velocity.tobytes() == data['velocity'].tobytes()


@pytest.mark.parametrize('key,value', [('iterations', -1), ('iterations', True), ('side', np.array([[2]])),
                                       ('endpoints', np.array([[0, -1]]))])
def test_invalid_input(dtype, key, value):
    data = _pair(dtype)
    data[key] = value
    with pytest.raises(ValueError):
        pbd_velocity_tangent(**data)


def _case(envs=1, particles=2, rounds=1):
    shape = (envs, particles - 1)
    position = np.zeros((envs, particles, 3), np.float32)
    position[..., 0] = np.arange(particles)
    indices = np.arange(particles)
    return dict(position=position, velocity=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], np.float32),
                endpoints=np.column_stack((indices[:-1], indices[1:])), valid=np.ones(position.shape[:2], bool),
                constraint_valid=np.ones(shape, bool), length_rate=np.zeros(shape, np.float32),
                side=np.zeros(shape, np.int8), iterations=rounds)


def _kernel_check(data, result, expected):
    np.testing.assert_array_equal(result.valid, expected.valid, strict=True)
    for name in ('velocity', 'impulse', 'residual'):
        actual, ref = getattr(result, name), getattr(expected, name)
        assert actual.dtype == ref.dtype == np.float32 and actual.shape == ref.shape
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(ref.astype(float)))
        diff = abs(actual.astype(float) - ref)
        ratio = diff / bound
        assert ratio.max(initial=0) <= 1, name
        frozen = (~data['valid'] | (data['inv_mass'] == 0)) if name == 'velocity' else ~expected.valid
        assert actual[frozen].tobytes() == ref[frozen].tobytes()


@pytest.fixture(params=['nki', 'trn2'])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.core.pbd_velocity_tangent import kernel as tangent
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    def execute(data, kernel=None, frame=0):
        before = {key: value.tobytes() for key, value in data.items() if isinstance(value, np.ndarray)}
        expected = reference(**data)
        model, packed = tangent.prepare(**data)
        if kernel is None:
            kernel = tangent.build(model)
        assert kernel.sbuf_peak <= 212984
        batches = []
        for index, args in enumerate(kernel.batches(packed)):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / f'{frame}-{index}'
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            if not len(model[1]):
                outputs = (outputs,)
            for name, output in zip(kernel.output_names, outputs, strict=True):
                assert output.dtype == (np.int32 if name == 'solvable' else np.float32)
                if name == 'solvable':
                    assert np.isin(output, (0, 1)).all()
                tail = (model[0], 3) if name == 'projected' else (len(model[1]), 1)
                assert output.shape == (128, 1, *tail)
            batches.append(outputs)
        assert len(batches) == (packed.nenv + 127) // 128
        arrays = [np.concatenate(parts)[:packed.nenv, 0] for parts in zip(*batches, strict=True)]
        if len(model[1]):
            result = tangent.VelocityTangent(arrays[0], arrays[1][..., 0], arrays[2][..., 0].astype(bool),
                                             arrays[3][..., 0])
        else:
            result = tangent.VelocityTangent(arrays[0], *(np.empty_like(field) for field in expected[1:]))
        _kernel_check(data, result, expected)
        for name, value in before.items():
            assert data[name].tobytes() == value
        return result, kernel

    return execute


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('side,target', [(0, -1.5), (1, 2), (-1, 6), (1, 6), (-1, 2)])
def test_prescribed_rate(run, side, target):
    data = _case()
    data['position'][0, 1] = [3, 4, 0]
    data['velocity'][0, 1] = [3, 4, -2]
    data['inv_mass'][0] = [1, .25]
    data['side'][:] = side
    data['length_rate'][:] = target
    result, _ = run(data)
    assert result.valid.item()
    if side * (5 - target) < 0:
        assert result.velocity.tobytes() == data['velocity'].tobytes()
        assert result.impulse.item() == result.residual.item() == 0


@pytest.mark.simulator
@pytest.mark.compiled
def test_pure_tangent(run):
    data = _case(rounds=2)
    data['position'][0, 1] = [3, 4, 0]
    data['velocity'][0, 0] = [-0., 0., 1.]
    data['velocity'][0, 1] = [-4., 3., 2.]
    result, _ = run(data)
    assert result.velocity.tobytes() == data['velocity'].tobytes()
    assert result.impulse.item() == result.residual.item() == 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('rounds', [0, 1, 3])
def test_kernel_shared_chain(run, rounds):
    data = _case(7, 3, rounds)
    data['velocity'][:, 2, 0] = np.arange(1, 8) * .5
    data['side'][:, 0] = 1
    data['inv_mass'][1::2, 0] = 0
    result, _ = run(data)
    if rounds:
        assert result.residual[0, 0] > 0
        assert (result.impulse[0, 0] < 0) == (rounds > 1)


@pytest.mark.simulator
@pytest.mark.compiled
def test_rebind_normal_and_activity(run):
    data = _case(7)
    data['velocity'][:, 1] = [2, -1, 3]
    data['side'][:] = 1
    data['constraint_valid'][2] = False
    first, kernel = run(data)
    data['position'][:, 1] = [0, 1, 0]
    data['side'][1:3] = -1
    data['constraint_valid'][2] = True
    data['constraint_valid'][3] = False
    data['length_rate'][4] = -2
    data['position'][5, 1] = 0
    data['inv_mass'][6] = 0
    second, _ = run(data, kernel, 1)
    assert first.impulse[0, 0] < 0 and second.impulse[0, 0] == 0
    assert second.impulse[1, 0] > 0 and second.impulse[4, 0] < 0
    assert second.valid[:, 0].tolist() == [True, True, True, False, True, False, False]


@pytest.mark.simulator
@pytest.mark.compiled
def test_tail_and_protected_slots(run):
    data = _case(129, 4, 2)
    rng = np.random.default_rng(176)
    for name in ('position', 'velocity', 'length_rate'):
        data[name][:] = rng.normal(size=data[name].shape)
    data['inv_mass'][:] = rng.uniform(.25, 2, data['inv_mass'].shape)
    data['side'][:] = rng.integers(-1, 2, data['side'].shape)
    data['inv_mass'][::3, :2] = 0
    data['velocity'][::3, :2] = np.nan
    data['position'][1::4, 2] = data['position'][1::4, 1]
    data['valid'][2::5, 3] = False
    for name in ('position', 'velocity', 'inv_mass'):
        data[name][~data['valid']] = np.nan
    data['constraint_valid'][::5, 1] = False
    data['length_rate'][::5, 1] = np.nan
    data['side'][::5, 1] = 42
    result, _ = run(data)
    assert not np.array_equal(result.velocity[0], result.velocity[-1])


@pytest.mark.simulator
@pytest.mark.compiled
def test_empty_rows(run):
    data = _case(7, 1)
    data['velocity'][:] = [1, -2, 3]
    data['inv_mass'][::2] = 0
    run(data)


@pytest.mark.simulator
def test_nki_public_launch(monkeypatch):
    from neuron_sim.pbd.core.pbd_velocity_tangent import kernel as tangent
    data = _case(129, 3, 2)
    data['velocity'][:, 2, 0] = np.arange(129) / 32
    data['side'][:, 0] = 1
    expected = reference(**data)
    from neuron_sim.runtime import executor

    launches = []
    launch = executor.launch

    def track(kernel, *args):
        launches.append(kernel.function)
        return launch(kernel, *args)

    monkeypatch.setattr(executor, 'launch', track)
    _kernel_check(data, tangent.pbd_velocity_tangent(**data), expected)
    assert len(launches) == 2 and launches[0] is launches[1]
    data['side'][0, 1] = 2
    with pytest.raises(ValueError, match='side'):
        tangent.pbd_velocity_tangent(**data)
