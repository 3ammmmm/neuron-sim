"""Check PBD recovery against prescribed free and projected displacements, exercise the recovery leaf with
independently prescribed particle motion, and verify it across frames in trn2 compiler simulation.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery as reference
from tests.support import fixtures as testing


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _check(dt, original, projected, inv_mass, valid, expected):
    inputs = dt, original, projected, inv_mass, valid
    snapshots = [array.copy() for array in inputs]
    with np.errstate(all='raise'):
        actual = pbd_velocity_recovery(*inputs)
    for array, before in zip(inputs, snapshots, strict=True):
        np.testing.assert_array_equal(array, before, strict=True)
    np.testing.assert_array_equal(actual[~valid | (inv_mass == 0)], 0)
    testing.assert_fields({'qvel': actual}, {'qvel': expected}, 'integrate_euler', dtype=original.dtype)
    return actual


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('step', [0.125, 0.5])
@pytest.mark.parametrize('case', ['free', 'last', 'opposite'])
def test_recovery(dtype, nenv, step, case):
    dt = np.array(step, dtype=dtype)
    rng = np.random.default_rng(1003)
    position, velocity, force = rng.integers(-32, 33, (3, nenv, 5, 3)).astype(dtype) / 8
    gravity = np.array([0.5, -1, -8], dtype=dtype)
    inv_mass = np.tile(np.array([2, 0, 1, 0.25, 1], dtype=dtype), (nenv, 1))
    valid = np.ones(inv_mass.shape, dtype=bool)
    valid[:, 2] = False
    valid[1::2, 4] = False
    inv_mass[::3, 4] = 0
    prediction = pbd_predict(dt, position, velocity, inv_mass, force, gravity, valid)
    dynamic = valid & (inv_mass > 0)
    free = dt * velocity + dt**2 * (gravity + force * inv_mass[..., None])
    free[~dynamic] = 0
    correction = np.zeros_like(position)
    if case == 'last':
        correction[-1, 3] = (0.25, -0.5, 0.125)
    elif case == 'opposite':
        correction[:, 0] = (0.5, 0.125, -0.25)
        correction[:, 3] = -correction[:, 0]
    projected = prediction.predicted_position + correction
    expected = (free + correction) / dt
    actual = _check(dt, prediction.original_position, projected, inv_mass, valid, expected)
    testing.assert_fields({'qvel': actual - prediction.predicted_velocity},
                          {'qvel': correction / dt}, 'integrate_euler', dtype=dtype)
    order = np.roll(np.arange(nenv), 1)
    _check(dt, prediction.original_position[order], projected[order], inv_mass[order], valid[order], expected[order])


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('count', [0, 4])
def test_stationary_and_masked(dtype, nenv, count):
    original = np.full((nenv, count, 3), 3, dtype=dtype)
    projected = original.copy()
    inv_mass = np.ones(original.shape[:2], dtype=dtype)
    valid = np.ones(inv_mass.shape, dtype=bool)
    inv_mass[:, 1::4] = 0
    valid[:, 2::4] = False
    projected[inv_mass == 0] = -5
    original[~valid] = projected[~valid] = np.inf
    _check(np.array(0.3, dtype=dtype), original, projected, inv_mass, valid, np.zeros_like(original))


@pytest.mark.parametrize('step', [0, -1, np.nan, np.inf, -np.inf, [0.125]])
def test_invalid_step(dtype, step):
    position = np.ones((1, 1, 3), dtype=dtype)
    with pytest.raises(ValueError, match='timestep'):
        pbd_velocity_recovery(step, position, position, np.ones((1, 1), dtype=dtype), np.ones((1, 1), bool))


def _frame(nenv, step, case):
    rng = np.random.default_rng(103)
    original, initial, acceleration = rng.integers(-16, 17, (3, nenv, 5, 3)).astype(np.float32) / 4
    mass = np.tile(np.array([1, 0, np.nan, 2, 0.25], np.float32), (nenv, 1))
    valid = np.ones_like(mass, dtype=bool)
    valid[:, 2] = False
    valid[1::2, 4] = False
    mass[::3, 4] = 0
    predicted = initial + step * acceleration
    if case == 'rest':
        predicted.fill(0)
    correction = np.zeros_like(original)
    if case == 'corrected':
        correction[-1, 3] = (0.25, -0.5, 0.125)
    displacement = step * predicted + correction
    projected = original + displacement
    projected[mass == 0] = -31
    original[~valid] = projected[~valid] = np.inf
    inactive = ~valid | (mass == 0)
    displacement[inactive] = predicted[inactive] = 0
    return (step, original, projected, mass, valid), displacement, predicted, correction


def _compare(actual, expected):
    testing.assert_fields({'qvel': actual}, {'qvel': expected}, 'integrate_euler', dtype=np.float32)


def _run(inputs):
    from neuron_sim.runtime import executor

    from neuron_sim.pbd.core.pbd_velocity_recovery import kernel

    snapshots = [array.copy() for array in inputs]
    expected = reference(*inputs)
    with patch.object(executor, 'launch', wraps=executor.launch) as launched, np.errstate(all='raise'):
        actual = kernel.pbd_velocity_recovery(*inputs)
    assert launched.call_count == (len(expected) + 127) // 128
    assert actual.dtype == np.float32 and actual.shape == expected.shape
    for array, before in zip(inputs, snapshots, strict=True):
        np.testing.assert_array_equal(array, before, strict=True)
        assert not np.shares_memory(actual, array)
    np.testing.assert_array_equal(actual[expected == 0], 0)
    _compare(actual, expected)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ['rest', 'free', 'corrected'])
@pytest.mark.parametrize('step', [np.float32(0.125), np.float32(0.5)])
def test_closed_form(nenv, case, step):
    inputs, displacement, predicted, correction = _frame(nenv, step, case)
    actual = _run(inputs)
    np.testing.assert_array_equal(actual * step, displacement, strict=True)
    np.testing.assert_array_equal(actual - predicted, correction / step, strict=True)


@pytest.mark.simulator
def test_reuse_build_across_frames():
    from neuron_sim.pbd.core.pbd_velocity_recovery import kernel

    leaf = kernel.build(5)
    assert leaf.instructions['DMA'] == 6 and leaf.instructions['Vector'] > 0
    assert 0 < leaf.sbuf_peak <= kernel.conv.CAPACITY
    with patch.object(kernel, 'build', return_value=leaf):
        inputs, *_ = _frame(129, np.float32(0.125), 'free')
        first = _run(inputs)
        step, original, projected, mass, valid = inputs
        projected[-1, 3] += (1, -2, 3)
        second = _run(inputs)
        np.testing.assert_array_equal(second[:-1], first[:-1])
        np.testing.assert_array_equal(second[-1, 3] - first[-1, 3], [8, -16, 24])
        original[:, 4] += 1
        mass[:, 3] = 0
        valid[:, 0] = False
        third = _run((step * 2, original[::-1], projected[::-1], mass[::-1], valid[::-1]))
        np.testing.assert_array_equal(third[:, :4], 0)
        moving = valid[::-1, 4] & (mass[::-1, 4] > 0)
        np.testing.assert_array_equal(third[moving, 4], first[::-1, 4][moving] / 2 - 4)


@pytest.mark.simulator
def test_subnormal_step_with_finite_quotient():
    step = np.float32(2.**-130)
    original = np.zeros((1, 2, 3), np.float32)
    expected = np.array([[[1, -2, 3], [0, 0, 0]]], np.float32)
    projected = step * expected
    projected[:, 1] = 1
    actual = _run((step, original, projected, np.array([[1, 0]], np.float32), np.ones((1, 2), bool)))
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_decimal_steps(nenv):
    inputs, displacement, *_ = _frame(nenv, np.float32(0.125), 'corrected')
    speeds = []
    for step in (np.float32(0.3), np.float32(0.6)):
        frame = (step, *inputs[1:])
        actual = _run(frame)
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(np.sign(actual), np.sign(displacement))
        _compare(actual * step, displacement)
        speeds.append(actual)
    _compare(speeds[0], 2 * speeds[1])


@pytest.mark.simulator
@pytest.mark.parametrize('shape', [(7, 0, 3), (0, 5, 3)])
def test_empty(shape):
    from neuron_sim.pbd.core.pbd_velocity_recovery import kernel

    original = np.empty(shape, np.float32)
    result = kernel.pbd_velocity_recovery(0.3, original, original, np.empty(shape[:2], np.float32),
                                          np.empty(shape[:2], bool))
    np.testing.assert_array_equal(result, original, strict=True)
    assert result is not original


@pytest.mark.simulator
@pytest.mark.parametrize('step', [0, -1, np.inf, -np.inf, np.nan, [0.125]])
def test_bad_step(step):
    from neuron_sim.pbd.core.pbd_velocity_recovery import kernel

    inputs, *_ = _frame(1, np.float32(0.125), 'free')
    with pytest.raises(ValueError, match='timestep'):
        kernel.pbd_velocity_recovery(step, *inputs[1:])


@pytest.mark.simulator
@pytest.mark.parametrize('bad_mass', [-1, -np.inf, np.nan])
def test_bad_mass(bad_mass):
    from neuron_sim.pbd.core.pbd_velocity_recovery import kernel

    inputs, *_ = _frame(129, np.float32(0.125), 'free')
    inputs[3][-1, 3] = bad_mass
    with pytest.raises(ValueError, match='inverse mass'):
        kernel.pbd_velocity_recovery(*inputs)


@pytest.mark.simulator
@pytest.mark.parametrize('index', [1, 2, 3, 4])
def test_bad_fields(index):
    from neuron_sim.pbd.core.pbd_velocity_recovery import kernel

    inputs, *_ = _frame(7, np.float32(0.125), 'free')
    bad = list(inputs)
    bad[index] = inputs[index][:, :-1]
    with pytest.raises(ValueError):
        kernel.pbd_velocity_recovery(*bad)
    bad[index] = inputs[index].astype(np.float64)
    with pytest.raises(ValueError if index == 4 else TypeError):
        kernel.pbd_velocity_recovery(*bad)


@pytest.fixture(params=[1, 7, 129])
def nenv(request):
    return request.param


@pytest.fixture
def compiled(nenv, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as recovery
    from tests.support.compiled import compile_trn2

    kernel = recovery.build(5)

    def run(label, inputs, displacement):
        step, original, projected, mass, valid = inputs
        expected = reference(*inputs)
        steps = np.broadcast_to(step, (nenv, 3))
        data = SimpleNamespace(nenv=nenv, timestep=steps, original_position=original,
                               projected_position=projected, inv_mass=mass, valid=valid)
        fields = (steps[:, None], original, projected, mass[..., None], valid[..., None].astype(np.int32))
        chunks = []
        for batch, args in enumerate(kernel.batches(data)):
            start = batch * 128
            count = min(128, nenv - start)
            assert count > 0
            rows = np.pad(np.arange(start, start + count), (0, 128 - count))
            for arg, field in zip(args, fields, strict=True):
                np.testing.assert_array_equal(arg, field[rows, None], strict=True)
            folder = tmp_path / f'{label}-{batch}'
            folder.mkdir()
            neff, output = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            assert output.shape == (128, 1, 5, 3) and output.dtype == np.float32
            chunks.append(output[:count, 0])
        assert len(chunks) == (nenv + 127) // 128
        actual = np.concatenate(chunks)
        assert actual.shape == (nenv, 5, 3) and np.isfinite(actual).all()
        _compare(actual, expected)
        np.testing.assert_array_equal(actual[~valid | (mass == 0)], 0)
        np.testing.assert_array_equal(np.sign(actual), np.sign(displacement))
        _compare(actual * step, displacement)
        return actual

    return run


@pytest.mark.compiled
def test_rest_and_signed_axis(nenv, compiled):
    inputs, displacement, *_ = _frame(nenv, np.float32(0.125), 'rest')
    _, original, projected, _, _ = inputs
    compiled('rest', inputs, displacement)
    for label, delta in [('positive', 0.5), ('negative', -0.25)]:
        displacement[-1, 3, 0] = delta
        projected[-1, 3, 0] = original[-1, 3, 0] + delta
        compiled(label, inputs, displacement)


@pytest.mark.compiled
def test_rebind_motion_step_and_mask(nenv, compiled):
    step = np.float32(0.125)
    free, motion, *_ = _frame(nenv, step, 'free')
    baseline = compiled('free', free, motion)
    inputs, displacement, predicted, correction = _frame(nenv, step, 'corrected')
    updated = compiled('corrected', inputs, displacement)
    _compare(updated - predicted, correction / step)
    _compare(updated - baseline, correction / step)

    _, original, projected, mass, valid = inputs
    slower = (np.float32(0.5), original, projected, mass, valid)
    scaled = compiled('slower', slower, displacement)
    _compare(4 * scaled, updated)
    mass[-1, 3] = 0
    masked = displacement.copy()
    masked[-1, 3] = 0
    compiled('fixed', slower, masked)
    mass[-1, 3] = 2
    valid[-1, 3] = False
    compiled('invalid', slower, masked)
    valid[-1, 3] = True
    restored = compiled('restored', slower, displacement)
    _compare(restored, scaled)


@pytest.mark.compiled
def test_compiled_decimal_steps(nenv, compiled):
    inputs, displacement, *_ = _frame(nenv, np.float32(0.125), 'corrected')
    first = compiled('decimal', (np.float32(0.3), *inputs[1:]), displacement)
    second = compiled('double', (np.float32(0.6), *inputs[1:]), displacement)
    _compare(first, 2 * second)
