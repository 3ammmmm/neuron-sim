"""Directed-edge replay and closed-form stage handoff checks.

Compare all stage histories and the single committed state with the reference.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.sph_dual_pressure.reference import sph_dual_pressure
from tests.support import compiled
from tests.support.chip_probe import resources


def _replay(pos, vel, mass, density, reference_density, valid, fixed, pair, pair_valid,
            grad_i, dt, divergence_iterations, density_iterations, min_neighbors=1):
    """Replay each environment in double precision using directed neighbor lists."""
    position, velocity, mass, density, gradients = (
        field.astype(np.float64) for field in (pos, vel, mass, density, grad_i))
    rest = np.broadcast_to(reference_density, mass.shape).astype(np.float64)
    nenv, count = mass.shape
    divergence = np.zeros((nenv, divergence_iterations + 1, count))
    rate = np.zeros((nenv, density_iterations + 1, count))
    prediction = np.zeros_like(rate)
    excess = np.zeros_like(rate)
    impulse = np.zeros_like(divergence[:, :-1])
    pressure = np.zeros_like(rate[:, :-1])
    intermediate = np.empty_like(velocity)
    for env, step in enumerate(np.broadcast_to(dt, (nenv,)).astype(np.float64)):
        weights, rho, speed = mass[env], density[env], velocity[env]
        active = valid[env] & (weights > 0) & np.isfinite(weights) & (rho > 0) & np.isfinite(rho)
        mobile = active & ~fixed[env]
        edges = [[] for _ in range(count)]
        for slot in np.flatnonzero(pair_valid[env]):
            left, right = pair[env, slot]
            if active[left] and active[right]:
                edges[left].append((right, gradients[env, slot]))
                edges[right].append((left, -gradients[env, slot]))

        center = np.zeros_like(speed)
        response = np.zeros(count)
        divisor = np.zeros(count)
        for row, neighbors in enumerate(edges):
            if not mobile[row]:
                continue
            mass_grad = np.zeros(3)
            neighbor_term = 0.
            for other, grad in neighbors:
                center[row] -= weights[other] / rho[other] * grad
                mass_grad += weights[other] * grad
                if mobile[other]:
                    neighbor_term += weights[other] * sum(grad * grad)
            response[row] = (1 / weights[row]) * sum(center[row] ** 2)
            for other, grad in neighbors:
                if mobile[other]:
                    block = weights[other] / rho[other] * grad
                    response[row] += (1 / weights[other]) * sum(block * block)
            divisor[row] = step * step * (sum(mass_grad ** 2) + weights[row] * neighbor_term)

        for iteration in range(divergence_iterations + 1):
            for row, neighbors in enumerate(edges):
                for other, grad in neighbors:
                    block = weights[other] / rho[other] * grad
                    divergence[env, iteration, row] += sum(block * (speed[other] - speed[row]))
            if iteration == divergence_iterations:
                break
            delta = impulse[env, iteration]
            for row in np.flatnonzero(response > 0):
                delta[row] = max(0., -divergence[env, iteration, row]) * .5 / response[row]
            for row in np.flatnonzero(response > 0):
                change = center[row] * delta[row]
                for other, grad in edges[row]:
                    change -= (weights[row] / rho[row] * grad) * delta[other]
                speed[row] += (1 / weights[row]) * change
        intermediate[env] = speed

        for iteration in range(density_iterations + 1):
            for row in np.flatnonzero(active):
                for other, grad in edges[row]:
                    rate[env, iteration, row] += weights[other] * sum((speed[row] - speed[other]) * grad)
                predicted = rho[row] + step * rate[env, iteration, row]
                prediction[env, iteration, row] = predicted
                excess[env, iteration, row] = max(0., predicted - rest[env, row])
                if iteration < density_iterations and divisor[row] > 0 and len(edges[row]) >= min_neighbors:
                    pressure[env, iteration, row] = .5 * excess[env, iteration, row] / divisor[row]
            if iteration == density_iterations:
                break
            delta = pressure[env, iteration]
            for row in np.flatnonzero(mobile):
                change = np.zeros(3)
                for other, grad in edges[row]:
                    change -= weights[other] * (step * (delta[row] + delta[other]) * grad)
                speed[row] += change
        position[env, mobile] += step * speed[mobile]
    return dict(divergence=divergence, divergence_vel=intermediate, divergence_pressure_delta=impulse,
                density_pressure_delta=pressure, density_rate=rate, predicted_density=prediction,
                constraint=excess, pos=position, vel=velocity)


def _reference_check(data):
    expected = _replay(**data)
    actual = sph_dual_pressure(**data)
    assert not np.shares_memory(actual['divergence_pressure_delta'], actual['density_pressure_delta'])
    worst = 0.
    for name, target in expected.items():
        result = actual[name]
        assert result.shape == target.shape and result.dtype == data['pos'].dtype
        if result.dtype == np.float64:
            assert_array_equal(result, target, err_msg=name)
        else:
            ratio = abs(result.astype(np.float64) - target) / ((1 + abs(target)) * 16 * np.finfo(np.float32).eps)
            assert np.all(ratio <= 1), (name, ratio.max())
            worst = max(worst, ratio.max(initial=0))
    return actual


def _wall(dtype=np.float64):
    return dict(pos=np.array([[[0, 0, 0], [1, 0, 0]]], dtype), vel=np.array([[[1, 0, 0], [0, 0, 0]]], dtype),
                mass=np.ones((1, 2), dtype), density=np.full((1, 2), 2, dtype), reference_density=1.5,
                valid=np.ones((1, 2), bool), fixed=np.array([[False, True]]), pair=np.array([[[0, 1]]]),
                pair_valid=np.ones((1, 1), bool), grad_i=np.array([[[1, 0, 0]]], dtype), dt=.5,
                divergence_iterations=2, density_iterations=2)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed,rest,first,second', [
    (1, 2, [1, .5], [.25, .125]),
    (0, 1.5, [0, 0], [1, .5]),
    (1, 1.5, [1, .5], [1.25, .625]),
    (0, 2, [0, 0], [0, 0]),
    (-1, 2, [0, 0], [0, 0]),
])
def test_wall_handoff(dtype, speed, rest, first, second):
    data = _wall(dtype)
    data['vel'][0, 0, 0] = speed
    data['reference_density'] = rest
    result = _reference_check(data)
    assert_array_equal(result['divergence_pressure_delta'][0, :, 0], first)
    assert_array_equal(result['density_pressure_delta'][0, :, 0], second)
    assert_array_equal(result['pos'][:, 1], data['pos'][:, 1])
    assert_array_equal(result['vel'][:, 1], data['vel'][:, 1])


@pytest.mark.parametrize('mode', ['empty', 'padding', 'invalid', 'mass', 'density', 'zero_gradient', 'fixed'])
def test_no_response(mode):
    data = _wall()
    if mode == 'empty':
        for name in ('pair', 'pair_valid', 'grad_i'):
            data[name] = data[name][:, :0]
    elif mode == 'padding':
        data['pair_valid'][:] = False
        data['pair'][:] = -1
        data['grad_i'][:] = np.nan
    elif mode == 'invalid':
        data['valid'][0, 1] = False
    elif mode in ('mass', 'density'):
        data[mode][0, 1] = np.nan
        data['fixed'][:] = False
        data['vel'][0, 1] = -1
    elif mode == 'zero_gradient':
        data['grad_i'][:] = 0
    else:
        data['fixed'][:] = True
    with np.errstate(all='raise'):
        result = _reference_check(data)
    assert_array_equal(result['vel'], data['vel'])
    assert_array_equal(result['divergence_pressure_delta'], 0)
    assert_array_equal(result['density_pressure_delta'], 0)
    assert result['pos'][0, 0, 0] == (0 if mode == 'fixed' else .5)


@pytest.mark.parametrize('first,second', [(0, 0), (0, 3), (3, 0), (2, 4)])
def test_continuous_frames(first, second):
    data = _wall()
    data.update(divergence_iterations=first, density_iterations=second)
    data['vel'][0, 1, 0] = .25
    for frame in range(4):
        data['pair_valid'][:] = frame != 1
        data['grad_i'][0, 0] = data['pos'][0, 1] - data['pos'][0, 0]
        data['density'][0, 0] = 2 + .125 * frame
        inputs = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
        result = _reference_check(data)
        for name, original in inputs.items():
            assert_array_equal(data[name], original)
        data.update(pos=result['pos'], vel=result['vel'])


def test_zero_dt_preserves_divergence_exit():
    data = _wall()
    data['dt'] = 0
    with np.errstate(all='raise'):
        result = _reference_check(data)
    assert_array_equal(result['pos'], data['pos'])
    assert_array_equal(result['density_pressure_delta'], 0)
    assert_array_equal(result['vel'], result['divergence_vel'])
    assert result['vel'][0, 0, 0] == .25


@pytest.mark.parametrize('dtype,nenv', [(np.float64, 7), (np.float32, 129)])
@pytest.mark.parametrize('minimum', [1, 2])
def test_shared_neighbors(dtype, nenv, minimum):
    rng = np.random.default_rng(351)
    shape = (nenv, 5)
    pos = rng.uniform(-.5, .5, (*shape, 3)).astype(dtype)
    pair = np.tile([[1, 0], [0, 2], [2, 1], [3, 2]], (nenv, 1, 1))
    grad = pos[:, pair[0, :, 1]] - pos[:, pair[0, :, 0]]
    fixed = np.zeros(shape, bool)
    fixed[::2, 3] = True
    enabled = np.ones(pair.shape[:2], bool)
    enabled[1::3, 1] = False
    data = dict(pos=pos, vel=-pos + rng.uniform(-.2, .2, pos.shape).astype(dtype),
                mass=rng.uniform(.8, 1.4, shape).astype(dtype), density=rng.uniform(1, 1.5, shape).astype(dtype),
                reference_density=rng.uniform(1, 1.5, shape).astype(dtype), valid=np.ones(shape, bool), fixed=fixed,
                pair=pair, pair_valid=enabled, grad_i=grad, dt=np.linspace(.5, 1, nenv, dtype=dtype),
                divergence_iterations=3, density_iterations=2, min_neighbors=minimum)
    result = _reference_check(data)
    assert_array_equal(result['vel'][:, 4], data['vel'][:, 4])
    assert_array_equal(result['pos'][:, 4], pos[:, 4] + data['dt'][:, None] * data['vel'][:, 4])
    assert_array_equal(result['vel'][fixed], data['vel'][fixed])
    assert_array_equal(result['pos'][fixed], pos[fixed])


CASES = ('both', 'divergence', 'density', 'moving_wall', 'isolated', 'invalid', 'zero_dt', 'minimum',
         'no_divergence_rounds', 'no_density_rounds', 'zero_rounds', 'tail')


def _case(case):
    nenv = 129 if case == 'tail' else (1 if case in ('both', 'divergence', 'density') else 7)
    shape = (nenv, 5)
    rng = np.random.default_rng(135)
    pos = rng.uniform(-1, 1, (*shape, 3)).astype(np.float32)
    vel = rng.uniform(-.5, .5, pos.shape).astype(np.float32)
    pair = np.tile([[0, 1], [2, 0], [1, 2], [3, 2]], (nenv, 1, 1)).astype(np.int32)
    grad = rng.uniform(-1, 1, (*pair.shape[:2], 3)).astype(np.float32)
    enabled = np.ones(pair.shape[:2], bool)
    mass = rng.uniform(.75, 1.5, shape).astype(np.float32)
    density = rng.uniform(1., 1.75, shape).astype(np.float32)
    rest = np.full(shape, 1.25, np.float32)
    fixed = np.zeros(shape, bool)
    fixed[::2, 3] = True
    valid = np.ones(shape, bool)
    dt = np.linspace(.5, 1., nenv, dtype=np.float32)
    first, second = 2, 2
    if case in ('both', 'divergence', 'density', 'moving_wall', 'zero_dt'):
        enabled[:, 1:] = False
        grad[:, 0] = [1, 0, 0]
        mass[:] = 1
        density[:] = 2
        rest[:] = 3 if case == 'divergence' else 1.5
        vel[:, 0] = [0 if case == 'density' else 1, 0, 0]
        vel[:, 1] = [.25 if case == 'moving_wall' else 0, 0, 0]
        fixed[:, 1] = True
        if case == 'zero_dt':
            dt[:] = 0
    elif case == 'isolated':
        enabled[:] = False
    elif case == 'invalid':
        mass[:3, 0] = [0, -1, np.inf]
        density[3:6, 2] = [0, np.nan, np.inf]
        valid[6, 1] = False
        grad[6, 0] = np.nan
    elif case == 'minimum':
        grad[0] = 0
        enabled[1::2, 1] = False
    elif case == 'tail':
        first = 3
        pair[:] = (pair + np.arange(nenv)[:, None, None]) % 4
        enabled[1::3, 1] = False
        vel[-1, 4] = [-4, 3, 1]
    else:
        first = 0 if case != 'no_density_rounds' else 2
        second = 0 if case != 'no_divergence_rounds' else 2
    pair[~enabled] = [-1, 99]
    grad[~enabled] = np.nan
    return dict(pos=pos, vel=vel, mass=mass, density=density, reference_density=rest, valid=valid, fixed=fixed,
                pair=pair, pair_valid=enabled, grad_i=grad, dt=dt, divergence_iterations=first,
                density_iterations=second, min_neighbors=2 if case == 'minimum' else 1)


def _check(case, data, actual):
    expected = sph_dual_pressure(**data)
    assert actual.keys() == expected.keys()
    assert not np.shares_memory(actual['density_pressure_delta'], actual['divergence_pressure_delta'])
    worst = (0., '', ())
    for name, target in expected.items():
        result = actual[name]
        assert result.dtype == target.dtype == np.float32 and result.shape == target.shape
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite])
        ratio = np.zeros(result.shape, np.float64)
        reference = target[finite].astype(np.float64)
        ratio[finite] = abs(result[finite] - reference) / ((abs(reference) + 1) * 16 * np.finfo(np.float32).eps)
        if ratio.size:
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[index] <= 1, (name, index, ratio[index], result[index], target[index])
            worst = max(worst, (float(ratio[index]), name, tuple(map(int, index))))
    static = (data['fixed'] | ~data['valid'] | ~np.isfinite(data['density']) | (data['density'] <= 0)
              | ~np.isfinite(data['mass']) | (data['mass'] <= 0))
    for name in ('pos', 'vel', 'divergence_vel'):
        np.testing.assert_array_equal(actual[name][static].view(np.uint32), expected[name][static].view(np.uint32))
        np.testing.assert_array_equal(actual[name][:, 4], expected[name][:, 4])
    for name in ('divergence_pressure_delta', 'density_pressure_delta'):
        np.testing.assert_array_equal(actual[name][expected[name] == 0], 0)
    if case == 'both':
        np.testing.assert_array_equal(actual['divergence_pressure_delta'][0, :, 0], [1, .5])
        np.testing.assert_array_equal(actual['density_pressure_delta'][0, :, 0], [1.25, .625])
        assert actual['divergence_vel'][0, 0, 0] == actual['density_rate'][0, 0, 0] == .25
        assert actual['pos'][0, 0, 0] == data['pos'][0, 0, 0] - .34375
    if case in ('isolated', 'zero_rounds', 'zero_dt'):
        np.testing.assert_array_equal(actual['pos'], expected['pos'])
        np.testing.assert_array_equal(actual['vel'], expected['vel'])


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    import nki

    from neuron_sim.sph.core.sph_dual_pressure import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _case(case)
    with simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
        actual = kernel.run(**data)
    assert simulate.call_count == (len(data['pos']) + 127) // 128
    _check(case, data, actual)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, monkeypatch, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_dual_pressure import kernel

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compile_trn2 = compiled.namespace()['compile_trn2']
    data = _case(case)
    nenv, count = data['mass'].shape
    first, second = data['divergence_iterations'], data['density_iterations']
    leaf = kernel.build(count, data['pair'].shape[1], first, second, min_neighbors=data['min_neighbors'])
    chunks = {name: [] for name in leaf.writes}
    for batch, args in enumerate(leaf.batches(SimpleNamespace(nenv=nenv, **data))):
        folder = tmp_path / str(batch)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        for name, output in zip(leaf.writes, outputs, strict=True):
            assert output.shape[:2] == (128, 1)
            chunks[name].append(output[:, 0])
    actual = {name: np.concatenate(parts)[:nenv] for name, parts in chunks.items()}
    for stage, rounds in (('divergence', first), ('density', second)):
        name = stage + '_pressure_delta'
        if not rounds:
            np.testing.assert_array_equal(actual[name], 0)
            actual[name] = actual[name][:, :0]
    _check(case, data, actual)
