"""Check repeated actions against individual event streams and hand sums, then exercise the same bounded repeat graph with different runtime event streams.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.actuation.core.action_repeat_reduce.reference import action_repeat_reduce
from neuron_sim.actuation.core.action_repeat_reduce.reference import action_repeat_reduce as reference
from tests.support import compiled

cases = pytest.mark.parametrize("nenv,tail,mode", [
    (1, (), "first"), (7, (3,), "holes"), (129, (2, 2), "mixed"),
    (7, (1,), "budget"), (1, (2,), "last"), (13, (2, 3), "random"),
])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize("end,expected", [(0, 2), (2, 5), (4, 7), (None, 7)])
@pytest.mark.parametrize("flags", [(True, False), (False, True), (True, True)])
def test_first_end(dtype, end, expected, flags):
    reward = np.array([[2, 4, 4, 8, 16]], dtype=dtype)
    obs = np.array([[11, 12, 13, 14, 15]], dtype=dtype)
    valid = np.ones_like(reward, dtype=bool)
    stop = np.zeros_like(valid)
    timeout = np.zeros_like(valid)
    count = 5 if end is None else end + 1
    if end is not None:
        stop[0, end], timeout[0, end] = flags
        stop[:, count:] = timeout[:, count:] = True
        reward[:, count:] = np.nan
        obs[:, count:] = -99
    result = action_repeat_reduce(reward, stop, timeout, obs, valid, 5, 0.5)
    assert_array_equal(result.reward, [expected])
    assert_array_equal(result.steps, [count])
    assert_array_equal(result.terminated, [end is not None and flags[0]])
    assert_array_equal(result.truncated, [end is not None and flags[1]])
    assert_array_equal(result.final_valid, [end is not None])
    assert_array_equal(result.observation, [10 + count])
    obs.fill(-1)
    result.observation.fill(-2)
    assert_array_equal(result.final_observation, [0 if end is None else 10 + count])


def test_holes_and_budget(dtype):
    reward = np.array([[np.nan, 6, np.inf, -8, np.nan]], dtype=dtype)
    valid = np.array([[False, True, False, True, True]])
    obs = np.arange(5, dtype=dtype).reshape(1, 5, 1)
    stop = np.array([[True, False, True, False, True]])
    result = action_repeat_reduce(reward, stop, stop, obs, valid, 2, 0.25)
    assert_array_equal(result.reward, [4])
    assert_array_equal(result.steps, [2])
    assert_array_equal(result.observation, [[3]])
    assert_array_equal(result.final_observation, [[0]])
    assert not (result.terminated | result.truncated | result.final_valid).any()


def _events(reward, stop, timeout, obs, valid, budget, gamma):
    scalar = reward.dtype.type
    total = scalar(0)
    weight = scalar(1)
    consumed = []
    empty = np.zeros(obs.shape[1:], dtype=scalar)
    for index in np.flatnonzero(valid)[:budget]:
        consumed.append(obs[index])
        total += reward[index] * weight
        if stop[index] or timeout[index]:
            return total, len(consumed), stop[index], timeout[index], obs[index], obs[index], True
        weight *= gamma
    return total, len(consumed), False, False, consumed[-1] if consumed else empty, empty, False


@pytest.mark.parametrize("nenv,nstep,width", [(1, 0, 3), (7, 5, 0), (129, 17, 4)])
def test_mixed_streams(dtype, nenv, nstep, width):
    rng = np.random.default_rng(2601)
    shape = (nenv, nstep)
    reward = rng.normal(size=shape).astype(dtype)
    obs = rng.normal(size=(*shape, 2, width)).astype(dtype)
    valid = rng.random(shape) < 0.8
    stop = rng.random(shape) < 0.12
    timeout = rng.random(shape) < 0.1
    budget = rng.integers(0, nstep + 3, size=nenv)
    gamma = rng.choice([0, 0.25, 0.97, 1], size=nenv).astype(dtype)
    valid[0] = False
    if nenv == 129:
        valid[-1] = True
        budget[-1] = nstep
        gamma[-1] = 0
        stop[-1, 0] = timeout[-1, 0] = True
        reward[-1, 1:] = np.inf
        obs[-1, 1:] = np.nan
    reward[~valid] = np.nan
    inputs = (reward, stop, timeout, obs, valid, budget, gamma)
    expected = [_events(*row) for row in zip(*inputs, strict=True)]
    for values in inputs:
        values.setflags(write=False)
    with np.errstate(invalid="raise", over="raise"):
        result = action_repeat_reduce(*inputs)
    for actual, column in zip(result, zip(*expected, strict=True), strict=True):
        assert_array_equal(actual, np.stack(column), strict=True)


@pytest.mark.parametrize("repeat,discount", [(-1, 1), (1.5, 1), ([1, 2], 1), (1, np.nan), (1, -0.1), (1, 1.1)])
def test_invalid_parameters(repeat, discount):
    reward = np.ones((1, 2))
    flag = np.zeros_like(reward, dtype=bool)
    with pytest.raises(ValueError):
        action_repeat_reduce(reward, flag, flag, reward, flag, repeat, discount)


def _inputs(nenv, tail, mode, version):
    rng = np.random.default_rng(1260 + version)
    shape = (nenv, 6)
    reward = rng.normal(size=shape).astype(np.float32)
    obs = rng.normal(size=shape + tail).astype(np.float32) + 10 * version
    valid = np.ones(shape, bool)
    stop = np.zeros(shape, bool)
    timeout = np.zeros(shape, bool)
    budget = 6 - version
    gamma = 0.5
    if mode == "first":
        stop[:, version * 2] = True
        timeout[:, 0] = not version
        reward[:, version * 2 + 1:] = np.inf
        obs[:, version * 2 + 1:] = np.nan
    elif mode == "last":
        timeout[:, budget - 1] = True
        reward[:] = [2, 4, 4, 8, 16, 32]
    elif mode == "holes":
        valid[:, ::2] = False
        valid[0] = False
        stop[:, ::2] = True
        timeout[:, 3 - 2 * version] = True
        reward[:, 5] = np.nan
        obs[:, 5] = np.inf
    elif mode == "budget":
        budget = np.roll(np.arange(7), version)
        stop[:, 4 - version] = True
        gamma = 1.
    else:
        valid[:] = rng.random(shape) < 0.8
        stop[:] = rng.random(shape) < 0.2
        timeout[:] = rng.random(shape) < 0.2
        budget = rng.integers(0, 9, nenv)
        gamma = rng.choice([0., 0.25, 0.97, 1.], nenv).astype(np.float32)
        valid[-1] = True
        budget[-1] = 6 - version
        gamma[-1] = 0
        stop[-1] = timeout[-1] = False
        timeout[-1, 1 + version] = True
        reward[-1, 2 + version:] = -np.inf
        obs[-1, 2 + version:] = np.nan
    reward[~valid] = np.nan
    obs[~valid] = -np.inf
    return reward, stop, timeout, obs, valid, budget, gamma


def _check(outputs, expected):
    assert len(outputs) == len(expected) == 7
    for name, actual, target in zip(expected._fields, outputs, expected, strict=True):
        assert actual.shape == target.shape
        if name == "reward":
            assert actual.dtype == np.float32
            error = np.abs(actual.astype(np.float64) - target)
            ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(target.astype(np.float64)) + 1))
            assert np.all(ratio <= 1)
        else:
            np.testing.assert_array_equal(actual, target, err_msg=name)


@pytest.mark.simulator
@cases
def test_level1(nenv, tail, mode):
    from neuron_sim.actuation.core.action_repeat_reduce import kernel
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        program = kernel.build(6, tail)
        results = []
        for version in range(2):
            inputs = _inputs(nenv, tail, mode, version)
            data = program.simulate(kernel.bind(*inputs))
            outputs = tuple(getattr(data, name) for name in program.writes)
            results.append((inputs, outputs))
    for inputs, outputs in results:
        expected = reference(*inputs)
        _check(tuple(value.reshape(target.shape) for value, target in zip(outputs, expected, strict=True)), expected)
        assert not np.shares_memory(outputs[4], outputs[5])


@pytest.mark.compiled
@cases
def test_level2(tmp_path, monkeypatch, nenv, tail, mode):
    from neuron_sim.actuation.core.action_repeat_reduce import kernel

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    compiler = compiled.namespace()
    program = kernel.build(6, tail)
    for version in range(2):
        inputs = _inputs(nenv, tail, mode, version)
        expected = reference(*inputs)
        chunks = []
        for batch, args in enumerate(program.batches(kernel.bind(*inputs))):
            folder = tmp_path / f"{version}-{batch}"
            folder.mkdir()
            neff, outputs = compiler["compile_trn2"](program.function, *args, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            for output, target in zip(outputs, expected, strict=True):
                assert output.dtype == (np.float32 if target.dtype == np.float32 else np.int32)
            chunks.append(outputs)
        actual = tuple(np.concatenate(parts)[:nenv].reshape(target.shape)
                       for parts, target in zip(zip(*chunks, strict=True), expected, strict=True))
        _check(actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize("nstep,tail", [(0, (3,)), (5, (2, 0)), (6, ()), (4, (2, 3))])
def test_level1_array_entry(nstep, tail):
    from neuron_sim.actuation.core.action_repeat_reduce import kernel
    from tests.support import kernel_contract_checks as _testing

    reward = np.ones((7, nstep), np.float32)
    valid = np.ones_like(reward, bool)
    obs = np.ones(reward.shape + tail, np.float32)
    inputs = (reward, ~valid, ~valid, obs, valid, np.uint64(2**63), 0.97)
    with _testing.simulator_only():
        actual = kernel.action_repeat_reduce(*inputs)
    _check(actual, reference(*inputs))
