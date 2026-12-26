"""Independent dense velocity Jacobian and closed-form projection checks.

All-field checks on runtime neighborhoods and every velocity commit.

Check physical trn2 outputs, including zero-round storage and tail batches.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.sph.core.sph_divergence.reference import sph_divergence
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _cloud(dtype, nenv=1):
    rng = np.random.default_rng(1504)
    vel = rng.integers(-20, 21, (nenv, 6, 3)).astype(dtype) / 8
    mass = np.ones((nenv, 6), dtype)
    mass[:, 3:5] = [2, 4]
    density = mass.copy()
    density[:, 3:5] = [4, 2]
    valid = np.ones_like(mass, bool)
    fixed = np.zeros_like(valid)
    fixed[:, 4] = True
    pair = np.tile([[1, 0], [0, 2], [3, 4], [-1, 98]], (nenv, 1, 1))
    grad = np.tile(np.array([[-1, 0, -1], [1, 0, -1], [0, 1, 0], [np.nan] * 3], dtype), (nenv, 1, 1))
    enabled = np.tile([True, True, True, False], (nenv, 1))
    enabled[1::3, 1] = False
    valid[2::3, 3] = False
    return dict(vel=vel, mass=mass, density=density, valid=valid, fixed=fixed,
                pair=pair, pair_valid=enabled, grad_i=grad)


def _dense(vel, mass, density, valid, fixed, pair, pair_valid, grad_i, iterations):
    nenv, count = mass.shape
    velocity = vel.astype(np.float64)
    response = np.zeros((nenv, count))
    divergence = np.zeros((nenv, iterations + 1, count))
    pressure = np.zeros((nenv, iterations, count))
    change = np.zeros((*pressure.shape, 3))
    for env in range(nenv):
        jacobian = np.zeros((count, count, 3))
        mobile = valid[env] & ~fixed[env]
        for slot in np.flatnonzero(pair_valid[env]):
            left, right = pair[env, slot]
            if not (valid[env, left] and valid[env, right]):
                continue
            for center, other, sign in ((left, right, 1), (right, left, -1)):
                volume = float(mass[env, other]) / float(density[env, other])
                jacobian[center, other] += sign * volume * grad_i[env, slot].astype(float)
        for particle in range(count):
            jacobian[particle, particle] = -jacobian[particle].sum(axis=0)
        operator = jacobian.reshape(count, 3 * count)
        mobility = np.diag(np.repeat(mobile / mass[env].astype(float), 3))
        lift = mobility @ operator.T
        response[env] = np.diag(operator @ lift) * mobile
        state = velocity[env].reshape(-1)
        for step in range(iterations + 1):
            residual = operator @ state
            divergence[env, step] = residual
            if step < iterations:
                for index in np.flatnonzero(response[env]):
                    pressure[env, step, index] = max(0, -residual[index]) / (2 * response[env, index])
                increment = lift @ pressure[env, step]
                change[env, step] = increment.reshape(count, 3)
                state += increment
    return dict(response=response, no_response=response == 0, divergence=divergence,
                pressure_delta=pressure, velocity_delta=change, vel=velocity)


def _check(data, iterations):
    expected = _dense(**data, iterations=iterations)
    actual = sph_divergence(**data, iterations=iterations)
    for key, target in expected.items():
        value = actual[key]
        assert value.shape == target.shape
        assert value.dtype == (np.bool_ if key == 'no_response' else data['vel'].dtype)
        if value.dtype == np.float32:
            ratio = np.abs(value - target) / ((np.abs(target) + 1) * 16 * np.finfo(np.float32).eps)
            assert ratio.max(initial=0) <= 1, key
        else:
            np.testing.assert_array_equal(value, target, err_msg=key)
    inactive = expected['no_response']
    np.testing.assert_array_equal(actual['vel'][inactive], data['vel'][inactive])
    np.testing.assert_array_equal(actual['pressure_delta'].swapaxes(1, 2)[inactive], 0)
    np.testing.assert_array_equal(actual['velocity_delta'].swapaxes(1, 2)[inactive], 0)
    return actual


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2, 5])
def test_dense_rounds(dtype, nenv, iterations):
    data = _cloud(dtype, nenv)
    original = {key: value.copy() for key, value in data.items()}
    _check(data, iterations)
    for key, value in data.items():
        np.testing.assert_array_equal(value, original[key])


def test_irregular_float32():
    data = _cloud(np.float32, 129)
    rng = np.random.default_rng(1505)
    for field in ('mass', 'density'):
        data[field][:] = rng.uniform(0.75, 1.5, data[field].shape)
    data['pair'][:, 3] = [2, 3]
    data['pair_valid'][:] = True
    data['grad_i'][:] = rng.normal(size=data['grad_i'].shape)
    _check(data, 4)


@pytest.mark.parametrize('speed', [-2, 0, 2])
def test_pair_direction(dtype, speed):
    data = _cloud(dtype)
    data['pair_valid'][:] = [True, False, False, False]
    data['grad_i'][0, 0] = [-1, 0, 0]
    data['vel'][:] = [0, 3, -1]
    data['vel'][0, 0, 0] = speed
    result = _check(data, 3)
    np.testing.assert_array_equal(result['divergence'][0, 0, :2], -speed)
    np.testing.assert_array_equal(result['divergence'][0, 1:, :2], max(0, -speed))
    np.testing.assert_array_equal(result['vel'][0, :2, 0], [min(speed, speed / 2), max(0, speed / 2)])


def test_uniform_translation(dtype):
    data = _cloud(dtype, 7)
    data['vel'][:] = [0.125, -4, 2]
    result = _check(data, 4)
    np.testing.assert_array_equal(result['divergence'], 0)
    np.testing.assert_array_equal(result['vel'], data['vel'])


def test_unequal_mobile_masses(dtype):
    data = _cloud(dtype)
    data['fixed'][:] = False
    data['vel'][0, 3:5, 1] = [4, 1]
    result = _check(data, 2)
    np.testing.assert_array_equal(result['vel'][0, 3:5, 1], [2, 2])
    np.testing.assert_array_equal(result['pressure_delta'][0, 0, 3:5], [1, 4])


def test_moving_wall(dtype):
    data = _cloud(dtype)
    data['vel'][0, 3:5] = [[2, 5, 7], [-3, 1, 8]]
    result = _check(data, 3)
    np.testing.assert_array_equal(result['divergence'][0, :, 3], [-8, -4, -2, -1])
    np.testing.assert_array_equal(result['pressure_delta'][0, :, 3], [2, 1, 0.5])
    np.testing.assert_array_equal(result['vel'][0, 3], [2, 1.5, 7])


@pytest.mark.parametrize('mode', ['empty', 'zero', 'cancel', 'fixed'])
def test_no_response(dtype, mode):
    data = _cloud(dtype)
    if mode == 'empty':
        for field in ('pair', 'pair_valid', 'grad_i'):
            data[field] = data[field][:, :0]
    elif mode == 'zero':
        data['grad_i'][:] = 0
    elif mode == 'cancel':
        data['fixed'][:] = True
        data['fixed'][0, 0] = False
        data['grad_i'][0, :2] = [1, 0, 0]
        data['vel'][0, 1:3, 0] = [1, -1]
    else:
        data['fixed'][:] = True
    with np.errstate(all='raise'):
        result = _check(data, 3)
    assert result['no_response'].all()
    if mode == 'cancel':
        np.testing.assert_array_equal(result['divergence'][0, :, 0], -2)


def test_invalid_samples(dtype):
    data = _cloud(dtype)
    data['mass'][0, 1:3] = [0, np.nan]
    data['density'][0, 4] = np.inf
    data['grad_i'][:] = np.nan
    with np.errstate(all='raise'):
        result = sph_divergence(**data, iterations=2)
    np.testing.assert_array_equal(result['vel'], data['vel'])
    np.testing.assert_array_equal(result['divergence'], 0)
    assert result['no_response'].all()


CASES = [
    ('wall', 1, 5), ('compression', 1, 1), ('expansion', 7, 2), ('translation', 7, 3),
    ('shared', 129, 4), ('shared', 7, 0), ('shared', 7, 1), ('shared', 7, 2),
    ('cancel', 1, 3), ('fixed', 7, 2), ('zero_gradient', 1, 2), ('disabled', 7, 2),
    ('mass', 7, 2), ('density', 7, 2), ('invalid', 7, 2), ('unequal', 7, 3), ('tail', 129, 3),
]


def make_inputs(case, nenv, rounds):
    rng = np.random.default_rng(115)
    edges = [[0, 1], [2, 0], [0, 3], [3, 2]] if case in ('shared', 'tail') else [[0, 1], [2, 0]]
    shape = (nenv, 1 + max(max(edge) for edge in edges))
    mass = np.ones(shape, np.float32)
    density = mass.copy()
    valid = np.ones(shape, bool)
    fixed = np.zeros(shape, bool)
    vel = np.zeros((*shape, 3), np.float32)
    vel[:, :3, 0] = [5, 1, -1]
    pair = np.tile(np.array(edges, np.int32), (nenv, 1, 1))
    enabled = np.ones(pair.shape[:2], bool)
    grad = np.zeros((*enabled.shape, 3), np.float32)
    grad[:, :, 0] = 1
    if case in ('shared', 'tail'):
        vel[:] = rng.uniform(-1, 1, vel.shape)
        grad[:] = rng.uniform(-1, 1, grad.shape)
        mass[:] = rng.uniform(.75, 2, shape)
        density[:] = rng.uniform(.75, 2, shape)
        fixed[::3, 2] = True
        pair[1::2] = 3 - pair[1::2]
        if case == 'tail':
            enabled[:-1, 1] = False
            pair[:-1, 1] = [-1, 97]
            grad[:-1, 1] = [np.nan, np.inf, -np.inf]
            valid[1::3, 3] = False
            vel[-1, 0] = [2, -1, .5]
    elif case == 'cancel':
        fixed[:, 1:] = True
        vel[:, 0] = 0
        vel[:, 1:3, 0] = [-1, 1]
    elif case == 'fixed':
        fixed[:] = True
    elif case == 'zero_gradient':
        grad[:] = 0
    elif case == 'disabled':
        enabled[:] = False
        pair[:] = -1
        grad[:] = np.nan
    elif case in ('mass', 'density', 'invalid'):
        if case == 'invalid':
            valid[:, 1] = False
        else:
            field = mass if case == 'mass' else density
            field[:, 1] = [0, -1, np.nan, np.inf, -np.inf, -2, 0]
        grad[:, 0] = np.nan
        vel[:, 1] = [np.inf, np.nan, -np.inf]
        vel[:, 2, 0] = 8
    else:
        enabled[:, 1] = False
        if case == 'wall':
            fixed[:, 1] = True
        elif case == 'expansion':
            vel[:, 0, 0] = -2
        elif case == 'translation':
            vel[:] = [.125, -4, 2]
        elif case == 'unequal':
            mass[:, 1] = np.arange(2, 9)
            density[:, 1] = 3
            grad[:, 0] = [.75, -.5, .25]
    return dict(vel=vel, mass=mass, density=density, valid=valid, fixed=fixed, pair=pair,
                pair_valid=enabled, grad_i=grad, iterations=rounds)


def check(case, actual, expected):
    assert actual.keys() == expected.keys()
    worst = (0., '', ())
    for name, target in expected.items():
        value = actual[name]
        assert value.dtype == target.dtype and value.shape == target.shape, name
        if name == 'no_response':
            np.testing.assert_array_equal(value, target)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        ratio = np.zeros(target.shape, np.float64)
        reference = target[finite].astype(np.float64)
        ratio[finite] = np.abs(value[finite] - reference) / ((np.abs(reference) + 1) * 16 * np.finfo(np.float32).eps)
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        if ratio.max(initial=0) > worst[0]:
            worst = (float(ratio.max()), name, tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape))))
    inactive = expected['no_response']
    for name in ('vel', 'response', 'pressure_delta', 'velocity_delta'):
        value, target = actual[name], expected[name]
        if name.endswith('_delta'):
            value, target = value.swapaxes(1, 2), target.swapaxes(1, 2)
        np.testing.assert_array_equal(value[inactive].view(np.uint32), target[inactive].view(np.uint32), err_msg=name)
    if case == 'wall':
        np.testing.assert_array_equal(actual['divergence'][0, :, 0], [-4, -2, -1, -.5, -.25, -.125])
        np.testing.assert_array_equal(actual['velocity_delta'][0, :, 0, 0], [-2, -1, -.5, -.25, -.125])
        assert actual['vel'][0, 0, 0] == 1.125
    if case == 'cancel':
        assert inactive.all()
        np.testing.assert_array_equal(actual['divergence'][0, :, 0], -2)


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv,rounds', CASES)
def test_level1(case, nenv, rounds):
    import nki

    from neuron_sim.sph.core.sph_divergence import kernel
    from tests.support.kernel_contract_checks import simulator_only

    inputs = make_inputs(case, nenv, rounds)
    original = {name: field.copy() for name, field in inputs.items() if isinstance(field, np.ndarray)}
    expected = sph_divergence(**inputs)
    with simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
        actual = kernel.run(**inputs)
    assert simulate.call_count == (nenv + 127) // 128
    check(case, actual, expected)
    for name, field in original.items():
        np.testing.assert_array_equal(inputs[name], field)


@pytest.mark.simulator
def test_empty_graph():
    from neuron_sim.sph.core.sph_divergence import kernel

    inputs = make_inputs('shared', 7, 2)
    for name in ('pair', 'pair_valid', 'grad_i'):
        inputs[name] = inputs[name][:, :0]
    check('empty', kernel.run(**inputs, G=2), sph_divergence(**inputs))


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv,rounds', CASES)
def test_compiled(case, nenv, rounds, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_divergence import kernel

    inputs = make_inputs(case, nenv, rounds)
    expected = sph_divergence(**inputs)
    actual = {name: np.empty_like(field) for name, field in expected.items()}
    compiler = compiled.fresh()
    leaf = kernel.build(inputs['mass'].shape[1], inputs['pair'].shape[1], rounds)
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    data = SimpleNamespace(nenv=nenv, **inputs)
    for batch, args in enumerate(leaf.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        report = resources(folder)
        assert report['instructions']['DMA'] == leaf.instructions['DMA'] == 14
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        for name, value in zip(leaf.writes, outputs, strict=True):
            chunk = actual[name][batch * 128:(batch + 1) * 128]
            if name == 'no_response':
                assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
            else:
                assert value.dtype == np.float32
            if chunk.size:
                chunk[:] = value.reshape(128, *chunk.shape[1:])[:len(chunk)]
            else:
                assert name in ('pressure_delta', 'velocity_delta') and not value.any()
    check(case, actual, expected)
