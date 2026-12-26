"""Closed-form single drive and independent dense end-state balances.

Both simulation levels compare every real row against the reference.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_inverse_feedforward import reference as pd_inverse_feedforward
from neuron_sim.actuation.pd.pd_inverse_feedforward import reference as numpy_ref


def _compare(result, expected, dtype):
    for actual, reference in zip(result, expected, strict=True):
        assert actual.shape == reference.shape and actual.dtype == dtype
    ratio = np.abs(np.stack(result) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1, ratio.max(axis=(1, 2))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("feedforward", [True, False])
def test_scalar_implicit(dtype, feedforward):
    result = pd_inverse_feedforward.step(
        np.array([[[2]]], dtype=dtype), 3, 1, -1, 2, 0.5, -2, 8, 4, 0.25,
        feedforward=feedforward, qfrc_applied=1,
    )
    ff = -1 if feedforward else 0
    velocity = ff / 14
    acceleration = 4 * (velocity + 1)
    force = 2 * acceleration + 2
    expected = [ff, force, force, acceleration, 1 - velocity / 4, 0.5 - velocity, -2 - acceleration]
    _compare(result, np.array(expected)[:, None, None], dtype)
    if not feedforward:
        np.testing.assert_array_equal(result[0], 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_bias_cancelled_once(dtype):
    result = pd_inverse_feedforward.step(np.array([[[4]]], dtype=dtype), -7, 0, 0, 0, 0, 0, 0, 0, 0.125)
    np.testing.assert_array_equal(np.stack(result)[:, 0, 0], [-7, -7, -7, 0, 0, 0, 0])


def _reference_inputs(dtype, count=1):
    index = np.arange(count)
    scale = (1 + index[:, None] / 256).astype(dtype)
    return dict(
        inertia=scale[:, :, None] * np.array([[3, -1], [-1, 2]], dtype=dtype),
        qfrc_bias=scale * [1.5, -0.75], qfrc_applied=scale * [-0.5, 0.25],
        qpos=scale * [-0.25, 0.5], qvel=scale * [0.5, -0.25],
        target_qpos=scale * [0.5, -0.25], target_qvel=scale * [0.25, 0.5],
        target_qacc=scale * [0.75, -1.25], kp=[4, 5], kd=[2, 1],
        timestep=(2 + index % 4) / 32, force_min=[-20, -20], force_max=[20, 20],
        enabled=True, passive=False, feedforward=True,
    )


def _dense(inputs, row):
    mass = inputs['inertia'][row].astype(float)
    timestep = float(inputs['timestep'][row])
    shape = inputs['inertia'].shape[:2]

    def vector(key):
        return np.broadcast_to(np.asarray(inputs[key], dtype=inputs['inertia'].dtype), shape)[row].astype(float)

    active = (vector('enabled') != 0) & (vector('passive') == 0)
    stiffness = np.diag(active * vector('kp'))
    damping = np.diag(active * vector('kd'))
    bias = vector('qfrc_bias')
    target = vector('target_qacc')
    ff = (mass @ target + bias) * active * vector('feedforward')
    identity = np.eye(2)
    zero = np.zeros_like(identity)
    system = np.block([[identity, -timestep * identity, zero],
                       [zero, mass, -timestep * identity],
                       [stiffness, damping, identity]])
    rhs = np.concatenate([vector('qpos'), mass @ vector('qvel') + timestep * (vector('qfrc_applied') - bias),
                          ff + stiffness @ vector('target_qpos') + damping @ vector('target_qvel')])
    raw = np.linalg.solve(system, rhs)[-2:]
    force = np.maximum(vector('force_min'), np.minimum(vector('force_max'), raw)) * active
    acceleration = np.linalg.solve(mass, force + vector('qfrc_applied') - bias)
    velocity = vector('qvel') + timestep * acceleration
    position = vector('qpos') + timestep * velocity
    return (ff, raw, force, acceleration, vector('target_qpos') - position,
            vector('target_qvel') - velocity, target - acceleration)


def _reference_check(inputs):
    expected = np.stack([_dense(inputs, row) for row in range(len(inputs['inertia']))], axis=1)
    result = pd_inverse_feedforward.step(**inputs)
    _compare(result, expected, inputs['inertia'].dtype)
    inactive = np.broadcast_to(np.logical_or(inputs['passive'], np.logical_not(inputs['enabled'])), result[0].shape)
    np.testing.assert_array_equal(np.stack(result[:3])[:, inactive], 0)
    np.testing.assert_array_equal(result[0][expected[0] == 0], 0)
    for key in ('force_min', 'force_max'):
        limit = np.broadcast_to(inputs[key], result[2].shape)
        saturated = expected[2] == limit
        np.testing.assert_array_equal(result[2][saturated], limit[saturated])
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize('changes', [
    {}, dict(feedforward=False), dict(kp=0, kd=0, qfrc_applied=0),
    dict(passive=[True, False], force_min=[1, -20]),
    dict(enabled=[True, False], force_max=[20, -1]), dict(enabled=False),
    dict(force_min=[-20, -1], force_max=[2, 20]),
])
def test_coupled_balance(dtype, changes):
    _reference_check(_reference_inputs(dtype) | changes)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_one_limit_changes_both_responses(dtype):
    inputs = _reference_inputs(dtype)
    free = _reference_check(inputs)
    limited = _reference_check(inputs | dict(force_max=[1, 20]))
    np.testing.assert_array_equal(free[1], limited[1])
    np.testing.assert_array_equal(limited[2][:, 0], 1)
    np.testing.assert_array_equal(free[2][:, 1], limited[2][:, 1])
    assert np.all(free[3] != limited[3])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_mixed_batch(dtype):
    inputs = _reference_inputs(dtype, 129)
    index = np.arange(129)[:, None]
    inputs.update(enabled=index % 5 != [2, 3], passive=index % 7 == [0, 4],
                  feedforward=index % 3 != [0, 1], force_min=[-20, -4], force_max=[4, 20])
    _reference_check(inputs)


def _kernel_inputs(count):
    index = np.arange(count)
    shift = (index[:, None] % 61).astype(np.float32) / 128
    return dict(inertia=np.array([[3, -1], [-1, 2]], np.float32) * (1 + shift[:, :, None]),
                qfrc_bias=shift + [1.5, -0.75], qfrc_applied=[-0.5, 0.25],
                qpos=[-0.25, 0.5], qvel=[0.5, -0.25], target_qpos=[0.5, -0.25],
                target_qvel=[0.25, 0.5], target_qacc=shift + [0.75, -1.25], kp=[4, 5], kd=[2, 1],
                timestep=(2 + index % 4) / 32)


def _kernel_check(actual, inputs):
    from neuron_sim.actuation.pd.pd_inverse_feedforward import kernel as pd

    expected = numpy_ref.step(**inputs)
    for name, got, ref in zip(pd.BINDING.writes, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        error = np.abs(got.astype(float) - ref)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(ref.astype(float))))
        assert ratio.max() <= 1, name
    active = np.logical_and(inputs.get('enabled', True), np.logical_not(inputs.get('passive', False)))
    inactive = ~np.broadcast_to(active, actual[0].shape)
    np.testing.assert_array_equal(np.stack(actual[:3])[:, inactive].view(np.uint32), 0)
    no_ff = inactive | np.logical_not(inputs.get('feedforward', True))
    np.testing.assert_array_equal(actual[0][no_ff].view(np.uint32), 0)
    for key in ('force_min', 'force_max'):
        if key in inputs:
            limit = np.broadcast_to(np.asarray(inputs[key], np.float32), actual[2].shape)
            clipped = expected[2] == limit
            np.testing.assert_array_equal(actual[2][clipped], limit[clipped])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, monkeypatch, tmp_path):
    from neuron_sim.actuation.pd.pd_inverse_feedforward import kernel as pd

    builds = {}
    launches = count()

    def execute(inputs):
        data = pd.bind(**inputs)
        size = data.inertia.shape[1]
        if size not in builds:
            builds[size] = pd.build(nv=size)
        kernel = builds[size]
        if request.param == 'nki':
            with monkeypatch.context() as guard:
                guard.setattr(numpy_ref, 'step', lambda *args, **kwargs: pytest.fail('reference fallback'))
                result = kernel.simulate(data)
            actual = tuple(getattr(result, name) for name in kernel.writes)
        else:
            from tests.support import compiled

            batches = []
            for args in kernel.batches(data):
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, output = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                compiled.instruction_counts(str(folder))
                assert len(output) == 7
                for tile in output:
                    assert tile.shape == (128, 1, size, 1) and tile.dtype == np.float32
                batches.append(output)
            actual = tuple(np.concatenate(parts)[:data.nenv, 0, :, 0] for parts in zip(*batches, strict=True))
        _kernel_check(actual, inputs)
        return actual

    return execute


def test_single(run):
    result = run(dict(inertia=np.array([[[2]]], np.float32), qfrc_bias=3, qpos=1, qvel=-1, target_qpos=2,
                      target_qvel=0.5, target_qacc=-2, kp=8, kd=4, timestep=0.25, qfrc_applied=1))
    np.testing.assert_array_equal(result[0], -1)
    assert abs(result[1].item() - 66 / 7) <= 16 * np.finfo(np.float32).eps * (1 + 66 / 7)


def test_coupled(run):
    run(_kernel_inputs(7))


def test_saturated(run):
    inputs = _kernel_inputs(5)
    free = run(inputs)
    limited = run(dict(inputs, force_min=[-1, -0.5], force_max=[1, 2]))
    np.testing.assert_array_equal(limited[1], free[1])
    np.testing.assert_array_equal(limited[2], np.tile([1, -0.5], (5, 1)))
    assert np.all(limited[3] != free[3])


def test_unavailable(run):
    inputs = dict(_kernel_inputs(3), enabled=[[False, True], [True, True], [False, False]],
                  passive=[[False, False], [False, True], [False, True]], force_min=[1, -4], force_max=[4, -1])
    result = run(inputs)
    assert np.all(result[3][-1] != 0)


def test_feedforward_only(run):
    inputs = dict(_kernel_inputs(4), kp=0, kd=0, feedforward=[[True, False], [False, True], [False, False], [True, True]])
    result = run(inputs)
    np.testing.assert_array_equal(result[1], result[0])
    assert np.all(result[0][-1] != 0)


def test_tail(run):
    index = np.arange(129)[:, None]
    run(dict(_kernel_inputs(129), enabled=index % 3 != 0, passive=index % 5 == 0, feedforward=index % 7 != 0,
             force_min=-5, force_max=8))


def test_rebind_target(run):
    inputs = _kernel_inputs(9)
    before = run(inputs)
    inputs['target_qacc'][-1, 1] += 2
    after = run(inputs)
    for first, second in zip(before, after, strict=True):
        np.testing.assert_array_equal(first[:-1], second[:-1])
        assert np.any(first[-1] != second[-1])
