"""Independent dense shaft Jacobian and closed-form differential cases.

Exercise the same runtime shaft states through both NKI execution levels.
"""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_differential.reference import run
from tests.constraint.core.test_efc_jac import compile_program
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _inputs(dtype, count=1, bodies=4):
    def tile(value):
        return np.broadcast_to(value, (count,) + np.shape(value)).astype(dtype)

    return dict(xquat=tile([[1, 0, 0, 0]] * bodies), omega=tile(np.zeros((bodies, 3))),
                inv_inertia=tile([np.eye(3)] * bodies), body_id=np.array([[0, 1], [0, 2], [0, 3]]),
                local_axis=tile([[0, 0, 1]] * 3), ratio=tile([2, -1, -1]), max_torque=tile(80),
                dt=tile(0.125), valid=np.ones(count, bool), impulse=tile(0))


def _dense(xquat, omega, inv_inertia, body_id, local_axis, ratio, max_torque, dt, valid, impulse):
    count = len(omega)
    incidence = np.eye(count)[body_id[:, 1]] - np.eye(count)[body_id[:, 0]]
    axes = np.empty((3, 3))
    for shaft, base in enumerate(body_id[:, 0]):
        mujoco.mju_rotVecQuat(axes[shaft], local_axis[shaft], xquat[base])
    jac = np.array([np.kron(signs, axis) for signs, axis in zip(incidence, axes, strict=True)])
    inverse = np.zeros((3 * count, 3 * count))
    for body, block in enumerate(inv_inertia):
        section = slice(3 * body, 3 * body + 3)
        inverse[section, section] = block
    initial = omega.ravel()
    speed = jac @ initial
    row = ratio @ jac
    error = row @ initial
    response = row @ inverse @ row
    budget = max_torque * dt if valid else 0.
    disabled = bool(not valid or response <= 0)
    total = delta = 0.
    if not disabled:
        delta = min(budget - impulse, max(-budget - impulse, -error / response))
        total = impulse + delta
    applied = ratio * delta
    final = initial + inverse @ (jac.T @ applied)
    expected = dict(speed=speed, velocity_error=error, response=response, budget=budget, impulse=total,
                    delta=delta, axis_impulse=applied, omega=final.reshape(omega.shape),
                    residual=row @ final, no_response=disabled)
    scales = dict(delta=abs(total) + abs(impulse), velocity_error=abs(ratio * speed).sum(),
                  residual=abs(ratio * (jac @ final)).sum())
    return expected, scales


def _check(inputs):
    before = {key: value.copy() for key, value in inputs.items()}
    rows = [_dense(**{key: value if key == 'body_id' else value[env].astype(float)
                      for key, value in inputs.items()}) for env in range(len(inputs['valid']))]
    with np.errstate(all='raise'):
        result = run(**inputs)
    for key, value in before.items():
        assert inputs[key].tobytes() == value.tobytes()
    dtype = inputs['omega'].dtype
    peak = 0.
    for key in rows[0][0]:
        actual = getattr(result, key)
        expected = np.array([row[key] for row, scales in rows])
        if key == 'no_response':
            np.testing.assert_array_equal(actual, expected, strict=True)
            continue
        assert actual.shape == expected.shape and actual.dtype == dtype
        scale = np.array([scales.get(key, np.abs(row[key])) for row, scales in rows])
        relative = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
        assert relative.max() <= 1, (key, relative.max(), relative.argmax())
        peak = max(peak, relative.max())
    fixed = ~inputs['inv_inertia'].any(axis=(-2, -1)) | result.no_response[:, None]
    assert result.omega[fixed].tobytes() == inputs['omega'][fixed].tobytes()
    for value in (result.impulse, result.delta, result.axis_impulse):
        assert not value[result.no_response].any()
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('shared', [False, True])
def test_dense(dtype, count, shared):
    rng = np.random.default_rng(5100 + count)
    inputs = _inputs(dtype, count, 7)
    inputs['body_id'][:] = [[0, 1], [1, 2], [3, 1]] if shared else [[0, 1], [2, 3], [4, 5]]
    for key in ('xquat', 'local_axis'):
        vectors = rng.normal(size=inputs[key].shape)
        inputs[key][:] = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    factor = rng.uniform(-0.5, 0.5, inputs['inv_inertia'].shape)
    inputs['inv_inertia'][:] = factor @ factor.swapaxes(-2, -1) + np.eye(3)
    inputs['omega'][:] = rng.uniform(-1, 1, inputs['omega'].shape)
    inputs['ratio'][:] = rng.uniform(-2, 2, (count, 3))
    inputs['dt'][:] = rng.uniform(0.01, 0.1, count)
    inputs['max_torque'][::2] = 1
    inputs['impulse'][:] = rng.uniform(-0.01, 0.01, count)
    inputs['valid'][5::11] = False
    inputs['inv_inertia'][2::7, 1] = 0
    inputs['inv_inertia'][4::13] = 0
    result = _check(inputs)
    assert result.omega[:, 6].tobytes() == inputs['omega'][:, 6].tobytes()


@pytest.mark.parametrize('inverse,drive,expected', [([1, 1, 1], 3, [1, 1, 1]),
                                                    ([1, 2, 4], 5, [3, 2, 4]),
                                                    ([1, 0, 2], 3, [1, 0, 2])])
def test_shared_housing(dtype, inverse, drive, expected):
    inputs = _inputs(dtype)
    inputs['inv_inertia'][0, 1:, 2, 2] = inverse
    inputs['omega'][0, :, 2] = [7, drive, 0, 0]
    result = _check(inputs)
    np.testing.assert_array_equal(result.axis_impulse, [[-2, 1, 1]])
    np.testing.assert_array_equal(result.omega[0, :, 2], [7, *expected])
    assert result.residual[0] == 0


def test_housing_reaction(dtype):
    inputs = _inputs(dtype)
    inputs['ratio'][:] = [1, -1, -1]
    inputs['omega'][0, 1, 2] = 4
    result = _check(inputs)
    assert result.response[0] == 4
    np.testing.assert_array_equal(result.omega[0, :, 2], [-1, 3, 1, 1])


@pytest.mark.parametrize('mode', ['cancel', 'disabled', 'fixed', 'zero_ratio'])
def test_no_response(dtype, mode):
    inputs = _inputs(dtype)
    inputs['omega'][0, :, 2] = [-0., 3, 1, 0]
    inputs['impulse'][:] = 1
    if mode == 'cancel':
        inputs['body_id'][:] = [0, 1]
    elif mode == 'disabled':
        inputs['valid'][:] = False
        inputs['dt'][:] = 0
    elif mode == 'fixed':
        inputs['inv_inertia'][:] = 0
    else:
        inputs['ratio'][:] = 0
    result = _check(inputs)
    assert result.no_response[0]
    np.testing.assert_array_equal(result.residual, result.velocity_error)


@pytest.mark.parametrize('sign', [-1, 1])
def test_accumulated_limit(dtype, sign):
    inputs = _inputs(dtype)
    inputs['max_torque'][:] = 4
    inputs['omega'][0, 1, 2] = 6 * sign
    first = _check(inputs)
    assert first.impulse[0] == -0.5 * sign and first.residual[0] == 9 * sign
    inputs.update(omega=first.omega, impulse=first.impulse)
    held = _check(inputs)
    assert held.delta[0] == 0
    inputs.update(omega=held.omega, impulse=held.impulse)
    inputs['omega'][0, 1, 2] -= 12 * sign
    reversed_row = _check(inputs)
    assert reversed_row.impulse[0] == 0.5 * sign and reversed_row.delta[0] == sign
    np.testing.assert_array_equal(reversed_row.axis_impulse, [[2 * sign, -sign, -sign]])


def test_zero_budget(dtype):
    inputs = _inputs(dtype)
    inputs['max_torque'][:] = 0
    inputs['omega'][0, 1, 2] = 2
    result = _check(inputs)
    assert not result.no_response[0] and result.residual[0] == 4
    np.testing.assert_array_equal(result.omega, inputs['omega'])


@pytest.mark.parametrize('key,value', [('body_id', [[0, 1], [2, 2], [0, 3]]),
                                       ('body_id', [[0, 1], [-1, 2], [0, 3]]),
                                       ('max_torque', -1), ('dt', 0)])
def test_invalid_inputs(dtype, key, value):
    inputs = _inputs(dtype)
    inputs[key] = value
    with pytest.raises(ValueError):
        run(**inputs)


def _case(case):
    if case in ('mixed', 'independent', 'shared_tail', 'wide'):
        count = 7 if case == 'mixed' else 129
        data = _inputs(np.float32, count, 7)
        data['body_id'][:] = [[0, 1], [2, 3], [4, 5]] if case == 'independent' else [[0, 1], [1, 2], [3, 1]]
        rng = np.random.default_rng(151 + count)
        for name in ('local_axis', 'xquat'):
            vectors = rng.normal(size=data[name].shape)
            data[name][:] = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
        factor = rng.uniform(-.5, .5, data['inv_inertia'].shape)
        data['inv_inertia'][:] = factor @ factor.swapaxes(-1, -2) + np.eye(3)
        data['inv_inertia'][2::7, 1] = 0
        data['inv_inertia'][4::13] = 0
        data['omega'][:] = rng.uniform(-1, 1, data['omega'].shape)
        data['ratio'][:] = rng.uniform(-2, 2, (count, 3))
        data['dt'][:] = rng.uniform(.01, .1, count)
        data['max_torque'][::2] = 1
        data['impulse'][:] = rng.uniform(-.01, .01, count)
        data['valid'][5::11] = False
        return data

    data = _inputs(np.float32)
    data['omega'][0, :, 2] = [-0., 3, 0, 0]
    if case == 'reaction':
        data['ratio'][:] = [1, -1, -1]
        data['omega'][0, 1, 2] = 4
    elif case == 'unequal':
        data['inv_inertia'][0, 1:, 2, 2] = [1, 2, 4]
        data['omega'][0, 1, 2] = 5
    elif case == 'locked':
        data['inv_inertia'][0, 2:, 2, 2] = [0, 2]
    elif case in ('limit', 'reverse', 'freewheel'):
        data['max_torque'][:] = 0 if case == 'freewheel' else 4
        data['omega'][0, 1, 2] = -6 if case == 'reverse' else 6
    elif case == 'off_diagonal':
        data['inv_inertia'][0, 1] = [[1, 0, .5], [0, 2, -.25], [.5, -.25, 1]]
    elif case == 'rotated':
        data['xquat'][0, 0] = [.5, .5, .5, .5]
        data['omega'][0, 1] = [3, 0, 0]
    elif case == 'opposed':
        data['body_id'][:] = [[0, 1], [1, 0], [2, 0]]
        data['ratio'][:] = [1, 1, -2]
        data['omega'][0, 2, 2] = 4
    elif case in ('disabled', 'cancel', 'fixed', 'zero_ratio'):
        data['impulse'][:] = 1
        if case == 'disabled':
            data['valid'][:] = False
            data['dt'][:] = 0
        elif case == 'cancel':
            data['body_id'][:] = [0, 1]
        elif case == 'fixed':
            data['inv_inertia'][:] = 0
        else:
            data['ratio'][:] = 0
    return data


def _compare(data, kernel, batches):
    expected = _check(data)
    assert kernel.writes == expected._fields
    count = len(data['omega'])
    actual = {}
    peak = 0.
    for name, target, parts in zip(kernel.writes, expected, zip(*batches, strict=True), strict=True):
        result = np.concatenate(parts).reshape(-1, *target.shape[1:])[:count]
        actual[name] = result
        if name == 'no_response':
            np.testing.assert_array_equal(result, target.astype(np.int32), strict=True)
            continue
        assert result.dtype == target.dtype == np.float32
        scale = abs(target.astype(float))
        if name == 'delta':
            scale = abs(expected.impulse.astype(float)) + abs(data['impulse'].astype(float))
        error = abs(result.astype(float) - target) / (16 * np.finfo(np.float32).eps * (1 + scale))
        assert error.max() <= 1, (name, error.max(), error.argmax())
        peak = max(peak, error.max())
    fixed = ~data['inv_inertia'].any(axis=(-1, -2)) | expected.no_response[:, None]
    assert actual['omega'][fixed].tobytes() == data['omega'][fixed].tobytes()
    for name in ('impulse', 'delta', 'axis_impulse'):
        dead = expected.no_response
        assert actual[name][dead].tobytes() == getattr(expected, name)[dead].tobytes()
    return actual


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('case', ['symmetric', 'reaction', 'unequal', 'locked', 'limit', 'freewheel', 'disabled',
                                  'cancel', 'fixed', 'zero_ratio', 'mixed', 'independent', 'wide', 'shared_tail',
                                  'reverse', 'off_diagonal', 'rotated', 'opposed'])
def test_differential(level, case, tmp_path):
    from nki import _config

    from neuron_sim.constraint.maximal.maximal_differential import kernel as maximal_differential
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    data = _case(case)
    count, bodies = data['omega'].shape[:2]
    group = 2 if case == 'wide' else 1
    kernel = maximal_differential.build(G=group, nbody=bodies, body_id=data['body_id'])
    assert kernel.instructions['DMA'] == 19 and kernel.instructions['Vector'] > 0
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    limited = case in ('limit', 'reverse')
    for step in range(3 if limited else 1):
        batches = []
        for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=count, **data))):
            if level == 'nki':
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / f'{step}-{index}'
                folder.mkdir()
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    outputs, _, counts = compile_program(kernel, args, folder)
                stats = resources(folder)
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                assert counts['TENSOR_TENSOR'] > 0 and counts['RECIPROCAL'] > 0
                assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
                assert stats['instructions']['DMA'] == kernel.instructions['DMA']
            batches.append(outputs)
        assert len(batches) == (count + 128 * group - 1) // (128 * group)
        result = _compare(data, kernel, batches)
        if limited:
            sign = 1 if case == 'limit' else -1
            assert result['impulse'][0] == sign * (-.5, -.5, .5)[step]
            assert result['delta'][0] == sign * (-.5, 0., 1.)[step]
            data.update(omega=result['omega'], impulse=result['impulse'])
            if step == 1:
                data['omega'][0, 1, 2] -= 12 * sign
        elif case == 'reaction':
            np.testing.assert_array_equal(result['omega'][0, :, 2], [-1, 3, 1, 1])
