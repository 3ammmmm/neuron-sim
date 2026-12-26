"""Independent scalar water filling, ordered by capacity per unit weight, and both NKI execution levels
compared to the independent float32 implementation.
"""

from contextlib import nullcontext
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_branch_fallback import reference as drive_branch_fallback
from neuron_sim.actuation.drives.drive_branch_fallback import reference as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def _reference(command, available, positive, negative, weight, history, step):
    positive, negative, weight, history, step = (
        np.broadcast_to(np.asarray(value, command.dtype), available.shape).astype(float)
        for value in (positive, negative, weight, history, step)
    )
    branch = np.zeros(available.shape)
    recovery = np.zeros_like(branch)
    for env, axis in np.ndindex(command.shape):
        target = float(command[env, axis])
        remaining = abs(target)
        order = []
        for index in range(available.shape[-1]):
            key = env, axis, index
            if not available[key]:
                continue
            ramp = recovery[key] = min(1., history[key] + step[key])
            limit = positive[key] if target >= 0 else negative[key]
            if weight[key] * ramp > 0:
                order.append((limit / weight[key], key, limit * ramp, weight[key] * ramp))
        order.sort()
        for position, (_, key, limit, strength) in enumerate(order):
            total = sum(item[3] for item in order[position:])
            amount = min(limit, remaining * strength / total)
            branch[key] = -amount if target < 0 else amount
            remaining = max(0., remaining - amount)
    shaft = branch.sum(axis=-1)
    return branch, command.astype(float) - shaft, shaft, recovery


def _reference_check(command, available, positive, negative, weight, history=1., step=1.):
    args = command, available, positive, negative, weight, history, step
    before = [np.copy(value) for value in args]
    branch, unmet, shaft, recovery = _reference(*args)
    with np.errstate(all='raise'):
        result = drive_branch_fallback.run(*args)
    for value, original in zip(args, before, strict=True):
        np.testing.assert_array_equal(value, original)
    terms = np.abs(branch).sum(axis=-1)
    scales = np.abs(branch), np.abs(command.astype(float)) + terms, terms, np.abs(recovery)
    peak = 0.
    for actual, expected, scale in zip(result, (branch, unmet, shaft, recovery), scales, strict=True):
        assert actual.shape == expected.shape and actual.dtype == command.dtype
        bound = 16 * np.finfo(command.dtype).eps * (scale + 1)
        ratio = np.abs(actual.astype(float) - expected) / bound
        assert np.all(ratio <= 1), ratio.max()
        peak = max(peak, ratio.max(initial=0))
    np.testing.assert_array_equal(result.branch_torque[branch == 0], 0)
    endpoints = (recovery == 0) | (recovery == 1)
    np.testing.assert_array_equal(result.recovery[endpoints], recovery[endpoints])
    np.testing.assert_array_equal(result.shaft_torque, result.branch_torque.sum(axis=-1))
    np.testing.assert_array_equal(result.unmet, command - result.shaft_torque)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('target, online, expected', [
    (12, [True, True, True], [2, 4, 6]),
    (12, [True, False, True], [3, 0, 9]),
    (12, [False, False, False], [0, 0, 0]),
    (-12, [True, True, True], [-3, -6, -3]),
    (-12, [False, True, True], [0, -7, -3]),
    (40, [True, True, True], [4, 8, 12]),
    (24, [True, True, True], [4, 8, 12]),
    (0, [True, True, True], [0, 0, 0]),
])
def test_direction_and_exit(dtype, target, online, expected):
    result = _reference_check(np.array([[target]], dtype), np.array([[online]]), [4, 8, 12], [5, 7, 3], [1, 2, 3])
    np.testing.assert_array_equal(result.branch_torque[0, 0], expected)
    assert result.unmet.item() == target - sum(expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cascading_saturation(dtype):
    result = _reference_check(np.array([[32]], dtype), np.ones((1, 1, 4), bool), [1, 9, 10.5, 30], 0, 1)
    np.testing.assert_array_equal(result.branch_torque[0, 0], [1, 9, 10.5, 11.5])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_weight_and_capacity(dtype):
    command = np.array([[10, -10, 5]], dtype)
    result = _reference_check(command, np.ones((1, 3, 3), bool), [0, 8, 12], [6, 0, 12],
                              [[1, 1, 0], [1, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.shaft_torque, [[8, -6, 0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_interrupted_recovery(dtype):
    history = 1.
    for online, target, ramp, expected in [
        (True, 10, 1, [5, 5]), (False, 10, 0, [10, 0]), (True, 5, .25, [4, 1]),
        (True, -12, .5, [-10, -2]), (False, -12, 0, [-10, 0]), (True, 0, .25, [0, 0]),
        (True, 15, .5, [10, 4]), (True, 14, .75, [8, 6]), (True, 14, 1, [7, 7]),
    ]:
        result = _reference_check(np.array([[target]], dtype), np.array([[[True, online]]]), [10, 8], [10, 4],
                                  1, history, [1, .25])
        np.testing.assert_array_equal(result.recovery, [[[1, ramp]]])
        np.testing.assert_array_equal(result.branch_torque, [[expected]])
        history = result.recovery


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv, branches', [(1, 1), (7, 3), (129, 6)])
def test_reordered_history(dtype, nenv, branches):
    rng = np.random.default_rng(6501)
    shape = (nenv, 3, branches)
    positive, negative, weight = rng.uniform(.1, 8, size=(3, *shape)).astype(dtype)
    step = rng.choice([0., .125, .25, .5, 1.], size=shape).astype(dtype)
    history = np.ones(shape, dtype)
    for _ in range(5):
        command = rng.uniform(-20, 20, size=shape[:2]).astype(dtype)
        available = rng.random(shape) > .3
        args = command, available, positive, negative, weight, history, step
        result = _reference_check(*args)
        order = rng.permutation(nenv)
        shuffled = _reference_check(*(value[order] for value in args))
        for original, permuted in zip(result, shuffled, strict=True):
            np.testing.assert_array_equal(permuted, original[order])
        history = shuffled.recovery[np.argsort(order)]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field, bad', [
    ('positive_capacity', -1), ('negative_capacity', np.nan), ('weight', np.inf),
    ('recovery', 1.1), ('recovery_step', -.5), ('available', [[[1]]]),
])
def test_invalid_parameters(dtype, field, bad):
    args = dict(available=np.ones((1, 1, 1), bool), positive_capacity=1, negative_capacity=1, weight=1)
    args[field] = bad
    with pytest.raises(ValueError):
        drive_branch_fallback.run(np.ones((1, 1), dtype), **args)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    if request.param == 'nki':
        return _testing.simulator_only
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    batches = count()

    def compiled(kernel, *args):
        folder = tmp_path / str(next(batches))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', compiled)
    return nullcontext


def _check(level, kernel, request, available, positive, negative, weight, history=1., step=1.):
    from neuron_sim.actuation.drives.drive_branch_fallback import kernel as device

    args = request, available, positive, negative, weight, history, step
    expected = numpy_ref.run(*args)
    with level():
        actual = kernel.simulate(device.frame(*args))
    terms = abs(expected.branch_torque.astype(float)).sum(axis=-1)
    scales = abs(expected.branch_torque.astype(float)), abs(request.astype(float)) + terms, terms, abs(
        expected.recovery.astype(float))
    for name, reference, scale in zip(numpy_ref.BranchResult._fields, expected, scales, strict=True):
        value = getattr(actual, name)
        assert value.dtype == np.float32 and value.shape == reference.shape
        error = abs(value.astype(float) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + scale))
        assert np.all(ratio <= 1), name
    np.testing.assert_array_equal(actual.recovery, expected.recovery, strict=True)
    inactive = expected.branch_torque == 0
    np.testing.assert_array_equal(actual.branch_torque[inactive].view(np.uint32), 0)
    capacity = np.where(request[..., None] < 0, np.asarray(negative, np.float32), np.asarray(positive, np.float32))
    assert np.all(abs(actual.branch_torque) <= capacity * expected.recovery)
    np.testing.assert_array_equal(actual.unmet, request - actual.shaft_torque)
    return actual


@pytest.mark.parametrize('target, online, expected', [
    (32, [True] * 4, [1, 9, 10.5, 11.5]),
    (-20, [True, False, True, True], [-2, 0, -8, -10]),
    (50, [True, False, True, False], [1, 0, 10.5, 0]),
    (-8, [False] * 4, [0, 0, 0, 0]),
])
def test_locked_once(level, target, online, expected):
    from neuron_sim.actuation.drives.drive_branch_fallback import kernel as device

    actual = _check(level, device.build(1, 4), np.array([[target]], np.float32), np.array([[online]]),
                    [1, 9, 10.5, 30], [2, 4, 8, 16], 1)
    bound = 16 * np.finfo(np.float32).eps
    np.testing.assert_allclose(actual.branch_torque[0, 0], expected, atol=bound, rtol=bound)
    np.testing.assert_allclose(actual.shaft_torque.item(), sum(expected), atol=bound, rtol=bound)


def test_rejoin(level):
    from neuron_sim.actuation.drives.drive_branch_fallback import kernel as device

    kernel = device.build(2, 3)
    assert kernel.input_names == device.BINDING.reads and kernel.dtypes[1] == np.int32
    history = 1.
    for online, target, fraction in [(False, 12, 0.), (True, 0, .25), (True, -9, .5), (False, 8, 0.)]:
        available = np.array([[[True, online, True], [online, True, False]]])
        result = _check(level, kernel, np.array([[target, 10]], np.float32), available,
                        [6, 8, 0], [3, 4, 9], [[1, 3, 0], [2, 0, 1]], history, .25)
        history = result.recovery
        assert history[0, 0, 1] == history[0, 1, 0] == fraction


@pytest.mark.parametrize('nenv, branches, group', [(7, 0, 1), (7, 1, 2), (129, 6, 1)])
def test_parallel_groups(level, nenv, branches, group):
    from neuron_sim.actuation.drives.drive_branch_fallback import kernel as device

    rng = np.random.default_rng(165)
    shape = (nenv, 3, branches)
    request = rng.uniform(-20, 20, shape[:2]).astype(np.float32)
    available = rng.random(shape) > .25
    available[::3, 1] = False
    positive, negative, weight = rng.uniform(.1, 8, size=(3, *shape)).astype(np.float32)
    weight[1::3, 2] = 0
    positive[::4, 0] = 0
    history = rng.random(shape, dtype=np.float32)
    _check(level, device.build(3, branches, G=group), request, available, positive, negative, weight, history, .125)


@pytest.mark.simulator
def test_public_run():
    from neuron_sim.actuation.drives.drive_branch_fallback import kernel as device
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        result = device.run(np.array([[12]], np.float32), np.ones((1, 1, 3), bool), 12, 4, [1, 2, 3])
    np.testing.assert_array_equal(result.branch_torque, [[[2, 4, 6]]])
