"""Closed-form budgets and a dense contact-space reference.

Compare the same physical inputs on both execution paths.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.noslip.noslip_spin_budget.reference import noslip_spin_budget
from neuron_sim.solver.noslip.noslip_spin_budget.reference import noslip_spin_budget as reference
from tests.support.chip_probe import resources

CASES = ('combined', 'spent', 'exhausted', 'spin_only', 'translation', 'fixed', 'singular', 'invalid',
         'zero_rounds', 'shared', 'tail')


def _pair(dtype):
    return dict(cvel=np.array([[[0]*6, [0, 0, 0, 0, 0, 7]]], dtype),
                inv_mass=np.array([[0, 1]], dtype), inv_inertia=np.array([[np.zeros((3, 3)), np.eye(3)]], dtype),
                body_id=np.array([[[0, 1]]]), frame=np.eye(3, dtype=dtype)[[2, 0, 1]][None, None],
                arm=np.zeros((1, 1, 2, 3), dtype), normal_impulse=np.array([[5]], dtype),
                friction=np.array([[[2, 2, .5]]], dtype), main_impulse=np.zeros((1, 1, 3), dtype),
                valid=np.ones((1, 1), bool))


def _run(data, iterations):
    before = {key: value.copy() for key, value in data.items()}
    with np.errstate(all='raise'):
        outputs = noslip_spin_budget(**data, iterations=iterations)
    for key, value in data.items():
        np.testing.assert_array_equal(value, before[key])
    for value in outputs:
        assert value.dtype == data['cvel'].dtype
        assert np.isfinite(value).all()
    fixed = (data['inv_mass'] == 0) & np.all(data['inv_inertia'] == 0, axis=(-2, -1))
    np.testing.assert_array_equal(outputs[1][fixed], data['cvel'][fixed])
    for value in outputs[::2]:
        np.testing.assert_array_equal(value[~data['valid']], 0)
    return outputs


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed, main, expected', [
    ([0, 0, -1], [0, 0, 0], [0, 0, 1]),
    ([0, 0, 4], [0, 0, 0], [0, 0, -2.5]),
    ([3, -4, 0], [0, 0, 0], [-3, 4, 0]),
    ([12, 0, 4], [0, 0, 0], [-6, 0, -2]),
    ([6, 0, 2], [0, -3, 1], [-3, 0, -1]),
    ([-8, 0, 0], [0, 0, -2], [2, 0, 0]),
    ([0, 0, 3], [6, 8, 0], [0, 0, 0]),
    ([1, 2, 3], [0, 0, 3], [0, 0, 0]),
    ([0, 0, 0], [1, 2, 0], [0, 0, 0]),
])
def test_shared_budget(dtype, speed, main, expected):
    data = _pair(dtype)
    data['cvel'][0, 1, [3, 4, 2]] = speed
    data['main_impulse'][:] = main
    impulse, velocity, slip = _run(data, 3)
    np.testing.assert_array_equal(impulse, [[expected]])
    np.testing.assert_array_equal(slip, [[np.add(speed, expected)]])
    target = data['cvel'].copy()
    target[0, 1, [3, 4, 2]] += expected
    np.testing.assert_array_equal(velocity, target)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['fixed', 'zero_load', 'zero_coeff', 'zero_rounds', 'invalid', 'empty'])
def test_no_change(dtype, case):
    data = _pair(dtype)
    data['cvel'][0, 0] = [0, 0, 2, -3, 4, 0]
    if case == 'fixed':
        data['inv_mass'][:] = data['inv_inertia'][:] = 0
    elif case == 'zero_load':
        data['normal_impulse'][:] = 0
    elif case == 'zero_coeff':
        data['friction'][:] = 0
    elif case == 'invalid':
        data['valid'][:] = False
        data['body_id'][:] = 999
        for key in ('frame', 'arm', 'normal_impulse', 'main_impulse', 'friction'):
            data[key][:] = np.nan
    elif case == 'empty':
        for key in ('body_id', 'frame', 'arm', 'normal_impulse', 'friction', 'main_impulse', 'valid'):
            data[key] = data[key][:, :0]
    impulse, velocity, slip = _run(data, 0 if case == 'zero_rounds' else 2)
    np.testing.assert_array_equal(velocity, data['cvel'])
    np.testing.assert_array_equal(impulse, np.zeros_like(data['main_impulse']))
    np.testing.assert_array_equal(slip, data['valid'][..., None] * [3, -4, -2])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['no_spin_response', 'spin_only', 'no_spin_friction'])
def test_reduced_block(dtype, mode):
    data = _pair(dtype)
    data['cvel'][0, 1] = [0, 0, 1, 2, -3, 7]
    data['arm'][0, 0, 1] = [1, 0, 0]
    if mode == 'no_spin_response':
        data['inv_inertia'][:] = 0
        expected = [-2, 2, 0]
    elif mode == 'spin_only':
        data['friction'][..., :2] = 0
        expected = [0, 0, -1]
    else:
        data['friction'][..., 2] = 0
        expected = [-2, 1, 0]
    impulse, _, slip = _run(data, 1)
    np.testing.assert_allclose(impulse, [[expected]], rtol=16*np.finfo(dtype).eps, atol=0)
    residual = [2, -3, 0] if mode == 'spin_only' else [0, 0, 1 + int(mode == 'no_spin_friction')]
    np.testing.assert_allclose(slip, [[residual]], rtol=0, atol=16*np.finfo(dtype).eps)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_singular_coupling(dtype):
    data = _pair(dtype)
    data['inv_mass'][:] = 0
    data['inv_inertia'][0, 1] = np.diag([0, 0, 1])
    data['arm'][0, 0, 1] = [1, 1, 0]
    data['cvel'][0, 1, 2] = 3
    impulse, velocity, slip = _run(data, 2)
    np.testing.assert_array_equal(impulse, 0)
    np.testing.assert_array_equal(velocity, data['cvel'])
    np.testing.assert_array_equal(slip, [[[-3, 3, 3]]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_eccentric_pair(dtype):
    data = _pair(dtype)
    data['inv_mass'][:] = .5
    data['inv_inertia'][:] = .5 * np.eye(3)
    data['arm'][0, :, :, 0] = [1, -1]
    data['cvel'][0, 1, 4] = 4
    impulse, velocity, slip = _run(data, 1)
    np.testing.assert_allclose(impulse, [[[0, -2, 0]]], rtol=16*np.finfo(dtype).eps, atol=0)
    expected = [[[0, 0, 1, 0, 1, 0], [0, 0, 1, 0, 3, 7]]]
    np.testing.assert_allclose(velocity, expected, rtol=16*np.finfo(dtype).eps, atol=0)
    np.testing.assert_array_equal(velocity[..., 5], data['cvel'][..., 5])
    np.testing.assert_allclose(slip, 0, rtol=0, atol=16*np.finfo(dtype).eps)


def _reference(cvel, inv_mass, inv_inertia, body_id, frame, arm, normal_impulse, friction, main_impulse,
               valid, iterations):
    width = cvel.shape[1] * 6
    probes = np.eye(width).reshape(width, -1, 6)
    for env, mask in enumerate(valid):
        mobility = np.zeros((width, width))
        for body, mass in enumerate(inv_mass[env]):
            start = 6 * body
            mobility[start:start+3, start:start+3] = inv_inertia[env, body]
            mobility[start+3:start+6, start+3:start+6] = mass * np.eye(3)
        rows = np.zeros((len(mask), 3, width))
        for slot in np.flatnonzero(mask):
            left, right = body_id[env, slot]
            probe = probes[:, [left, right]]
            points = probe[..., 3:] + np.cross(probe[..., :3], arm[env, slot])
            rows[slot, :2] = frame[env, slot, 1:] @ (points[:, 1] - points[:, 0]).T
            rows[slot, 2] = (probe[:, 1, :3] - probe[:, 0, :3]) @ frame[env, slot, 0]
        jac = rows.reshape(-1, width)
        matrix = jac @ mobility @ jac.T
        initial = cvel[env].astype(np.float64).ravel()
        free = jac @ initial
        impulse = np.zeros_like(free)
        for _ in range(iterations):
            for slot in np.flatnonzero(mask):
                block = slice(3*slot, 3*slot+3)
                coeff = friction[env, slot].astype(np.float64)
                used = np.sqrt(sum((main_impulse[env, slot] / coeff)**2))
                budget = max(0, normal_impulse[env, slot] - used)
                impulse[block] = 0
                rhs = -free[block] - matrix[block] @ impulse
                trial = np.linalg.solve(matrix[block, block], rhs)
                length = np.sqrt(sum((trial / coeff)**2))
                impulse[block] = trial if length <= budget else trial * (budget / length)
        response = mobility @ jac.T
        velocity = initial + response @ impulse
        velocity_terms = abs(initial) + abs(response) @ abs(impulse)
        slip_terms = abs(free) + abs(matrix) @ abs(impulse)
        yield ((impulse, abs(impulse) + 1), (velocity, iterations * (velocity_terms + 1)),
               (jac @ velocity, iterations * (slip_terms + 1)))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [1, 4])
def test_shared_bodies(dtype, nenv, iterations):
    rng = np.random.default_rng(48)
    shape = (nenv, 4)
    tensor = rng.normal(size=(*shape, 3, 3)) * .3
    frame = np.linalg.qr(rng.normal(size=tensor.shape))[0]
    data = dict(cvel=rng.normal(size=(*shape, 6)), inv_mass=rng.uniform(.6, 1.5, shape),
                inv_inertia=tensor @ tensor.swapaxes(-1, -2) + np.eye(3), frame=frame,
                arm=rng.uniform(-.4, .4, (*shape, 2, 3)), normal_impulse=rng.uniform(.3, 3, shape),
                friction=rng.uniform(.3, 1.2, (*shape, 3)), main_impulse=rng.uniform(-.2, .2, (*shape, 3)))
    data = {key: value.astype(dtype) for key, value in data.items()}
    data['inv_mass'][:, 0] = data['inv_inertia'][:, 0] = 0
    data['body_id'] = np.tile([[0, 1], [1, 2], [3, 1], [2, 0]], (nenv, 1, 1))
    data['valid'] = np.ones(shape, bool)
    data['valid'][1::3, 1] = False
    outputs = _run(data, iterations)
    ratios = np.zeros(3)
    for env, want in enumerate(_reference(**data, iterations=iterations)):
        for index, (target, scale) in enumerate(want):
            bound = 16 * np.finfo(dtype).eps * (scale if dtype == np.float32 else abs(target) + 1)
            error = abs(outputs[index][env].ravel() - target)
            ratios[index] = max(ratios[index], np.max(error / bound))
    assert np.all(ratios <= 1)
    order = rng.permutation(nenv)
    shuffled = _run({key: value[order] for key, value in data.items()}, iterations)
    for actual, original in zip(shuffled, outputs, strict=True):
        np.testing.assert_array_equal(actual, original[order])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_negative_iterations(dtype):
    with pytest.raises(ValueError, match='iterations'):
        noslip_spin_budget(**_pair(dtype), iterations=-1)


def _shared(nenv):
    rng = np.random.default_rng(148)
    shape = (nenv, 3)
    tensor = rng.normal(size=(*shape, 3, 3)) * .3
    data = dict(cvel=rng.normal(size=(*shape, 6)), inv_mass=rng.uniform(.6, 1.5, shape),
                inv_inertia=tensor @ tensor.swapaxes(-1, -2) + np.eye(3),
                frame=np.linalg.qr(rng.normal(size=(nenv, 2, 3, 3)))[0],
                arm=rng.uniform(-.4, .4, (nenv, 2, 2, 3)), normal_impulse=rng.uniform(.3, 3, (nenv, 2)),
                friction=rng.uniform(.3, 1.2, (nenv, 2, 3)), main_impulse=rng.uniform(-.2, .2, (nenv, 2, 3)))
    data = {name: value.astype(np.float32) for name, value in data.items()}
    order = rng.random(shape).argsort(axis=1).astype(np.int32)
    data['body_id'] = order[:, [[0, 1], [1, 2]]]
    data['valid'] = np.ones((nenv, 2), bool)
    data['valid'][1::4, 1] = False
    data['inv_mass'][::3, 0] = data['inv_inertia'][::3, 0] = 0
    return data


def _case(case):
    if case in ('shared', 'tail'):
        return _shared(7 if case == 'shared' else 129), 3 if case == 'shared' else 2
    data = dict(cvel=np.array([[[0]*6, [0, 0, 4, 12, 0, 7]]], np.float32),
                inv_mass=np.array([[0, 1]], np.float32), inv_inertia=np.array([[np.zeros((3, 3)), np.eye(3)]],
                                                                             np.float32),
                body_id=np.array([[[0, 1]]], np.int32), frame=np.eye(3, dtype=np.float32)[[2, 0, 1]][None, None],
                arm=np.zeros((1, 1, 2, 3), np.float32), normal_impulse=np.array([[5]], np.float32),
                friction=np.array([[[2, 2, .5]]], np.float32), main_impulse=np.zeros((1, 1, 3), np.float32),
                valid=np.ones((1, 1), bool))
    if case == 'spent':
        data['main_impulse'][:] = [0, -3, 1]
    elif case == 'exhausted':
        data['main_impulse'][:] = [6, 8, 0]
    elif case == 'spin_only':
        data['friction'][..., :2] = 0
    elif case == 'translation':
        data['inv_inertia'][:] = 0
        data['arm'][0, 0, 1] = [1, 0, 0]
    elif case == 'fixed':
        data['inv_mass'][:] = data['inv_inertia'][:] = 0
    elif case == 'singular':
        data['inv_mass'][:] = 0
        data['inv_inertia'][0, 1] = np.diag([0, 0, 1])
        data['arm'][0, 0, 1] = [1, 1, 0]
    elif case == 'invalid':
        data['valid'][:] = False
        data['body_id'][:] = [-1, 999]
        for name in ('frame', 'arm', 'friction', 'main_impulse', 'normal_impulse'):
            data[name][:] = np.nan
    return data, 0 if case == 'zero_rounds' else 1


def _compiled(data, iterations, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.noslip.noslip_spin_budget.kernel import build

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled

    nenv, nslot = data['valid'].shape
    kernel = build(nbody=data['cvel'].shape[1], nslot=nslot, iterations=iterations)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **data))):
        folder = tmp_path / str(index)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        counts = compiled.instruction_counts(folder)
        assert Path(neff).stat().st_size > 0 and counts['TENSOR_TENSOR'] and counts['COPY_PREDICATED']
        if nenv - 128 * index < 128:
            start = nenv - 128 * index
            for output, first in zip(outputs, batches[0] if batches else outputs, strict=True):
                np.testing.assert_array_equal(output[start:], np.broadcast_to(first[0], output[start:].shape))
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    return tuple(np.concatenate(parts).reshape(-1, *data[name].shape[1:])[:nenv]
                 for parts, name in zip(zip(*batches, strict=True), ('friction', 'cvel', 'friction'), strict=True))


def _check(case, data, actual, expected):
    for name, result, target in zip(('impulse', 'cvel', 'slip'), actual, expected, strict=True):
        assert result.dtype == target.dtype == np.float32 and result.shape == target.shape
        assert np.isfinite(result).all()
        error = abs(result.astype(np.float64) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (abs(target.astype(np.float64)) + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, result[worst], target[worst])
        if case in ('fixed', 'singular', 'exhausted', 'invalid', 'zero_rounds'):
            np.testing.assert_array_equal(result, target)
    fixed = (data['inv_mass'] == 0) & (data['inv_inertia'] == 0).all(axis=(-1, -2))
    np.testing.assert_array_equal(actual[1][fixed], data['cvel'][fixed])
    for value in actual[::2]:
        np.testing.assert_array_equal(value[~data['valid']], 0)
    np.testing.assert_array_equal(actual[0][data['friction'] == 0], 0)
    if case == 'translation':
        np.testing.assert_array_equal(actual[0][..., 2], 0)
    if case in ('combined', 'spent'):
        impulse = [-6, 0, -2] if case == 'combined' else [-3, 0, -1]
        np.testing.assert_allclose(actual[0][0, 0], impulse, rtol=16 * np.finfo(np.float32).eps, atol=0)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.solver.noslip.noslip_spin_budget.kernel import noslip_spin_budget
    from tests.support import kernel_contract_checks as _testing

    data, iterations = _case(case)
    expected = reference(**data, iterations=iterations)
    with _testing.simulator_only():
        actual = noslip_spin_budget(**data, iterations=iterations)
    _check(case, data, actual, expected)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path, monkeypatch):
    data, iterations = _case(case)
    expected = reference(**data, iterations=iterations)
    actual = _compiled(data, iterations, tmp_path, monkeypatch)
    _check(case, data, actual, expected)
