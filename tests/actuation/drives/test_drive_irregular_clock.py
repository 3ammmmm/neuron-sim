"""Independent scalar event timelines and affine matrix exponentials.

Run the same irregular timelines through NKI and compiled trn2 simulation.
"""

import math
from functools import cache

import numpy as np
import pytest
expm = pytest.importorskip("scipy.linalg").expm

from neuron_sim.actuation.drives.drive_irregular_clock import reference as clock  # noqa: E402
from neuron_sim.actuation.drives.drive_irregular_clock import reference  # noqa: E402
from tests.support.chip_probe import resources  # noqa: E402
from tests.constraint.core.test_efc_jac import compile_program  # noqa: E402


def _model(dtype, order):
    if order == 1:
        return dict(tau=np.array([0.25, 0.5, 1], dtype))
    return dict(omega=np.array([2, 1, 1.5], dtype), damping=np.array([0.25, 1, 2], dtype))


def _reference_state(dtype, nenv, capacity):
    rng = np.random.default_rng(70)
    return clock.IrregularClockState(
        np.arange(nenv, dtype=dtype) / 8,
        *(rng.uniform(-1, 1, (nenv, 3)).astype(dtype) for _ in range(3)),
        np.zeros((nenv, capacity), dtype), rng.uniform(-1, 1, (nenv, capacity, 3)).astype(dtype),
        np.full(nenv, capacity, np.int32),
    )


@cache
def _matrix(freq, ratio, duration):
    generator = np.array([[0, 1, 0], [-freq**2, -2 * ratio * freq, freq**2], [0, 0, 0]])
    return expm(generator * duration)


def _reference(state, timestep, model, reset=False):
    result = clock.IrregularClockState(*(field.astype(float) for field in state[:-1]), state.count.copy())
    result.event_time.fill(0)
    result.event_ctrl.fill(0)
    result.count.fill(0)
    result.time[:] += timestep
    if 'tau' in model:
        result.act_dot.fill(0)
    for env, start in enumerate(state.time):
        if np.broadcast_to(reset, state.time.shape)[env]:
            for field in (result.ctrl, result.act, result.act_dot):
                field[env] = 0
            continue
        finish = result.time[env]
        changes = {float(start): state.ctrl[env]}
        future = []
        for slot in range(state.count[env]):
            when = float(state.event_time[env, slot])
            if when > finish:
                future.append((when, slot))
            elif when >= start:
                changes[when] = state.event_ctrl[env, slot]
        for dest, (when, slot) in enumerate(sorted(future)):
            result.event_time[env, dest] = when
            result.event_ctrl[env, dest] = state.event_ctrl[env, slot]
        result.count[env] = len(future)
        boundaries = sorted(changes) + [finish]
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            duration = right - left
            targets = changes[left]
            result.ctrl[env] = targets
            for axis, target in enumerate(targets.astype(float)):
                value = result.act[env, axis]
                if 'tau' in model:
                    decay = math.exp(-duration / float(model['tau'][axis]))
                    result.act[env, axis] = decay * value + (1 - decay) * target
                else:
                    matrix = _matrix(float(model['omega'][axis]), float(model['damping'][axis]), duration)
                    updated = matrix @ [value, result.act_dot[env, axis], target]
                    result.act[env, axis], result.act_dot[env, axis] = updated[:2]
    return result


def _reference_check(actual, expected, dtype):
    for name in actual._fields:
        value = getattr(actual, name)
        reference = getattr(expected, name)
        assert value.shape == reference.shape
        assert value.dtype == (np.int32 if name == 'count' else dtype)
        if name in ('act', 'act_dot'):
            bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
            ratio = np.max(np.abs(value.astype(float) - reference) / bound)
            assert ratio <= 1
        else:
            np.testing.assert_array_equal(value, reference)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order', [1, 2])
def test_reference_intermediate_pulse(dtype, order):
    state = _reference_state(dtype, 1, 2)
    for field in (state.act, state.act_dot, state.ctrl):
        field.fill(0)
    state.event_time[0] = [0.75, 0.125]
    state.event_ctrl[0] = [[0, 0, 0], [1, -1, 1]]
    model = _model(dtype, order)
    result = clock.run(state, 1, **model)
    _reference_check(result, _reference(state, 1, model), dtype)
    assert np.all(result.act != 0)
    assert not result.ctrl.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order', [1, 2])
def test_zero_step_expiry_ties_and_endpoints(dtype, order):
    state = _reference_state(dtype, 1, 7)
    state.event_time[0] = [0.25, 0, -1, 0.25, 0.5, 0, -0.125]
    model = _model(dtype, order)
    initial = clock.run(state, 0, **model)
    _reference_check(initial, _reference(state, 0, model), dtype)
    np.testing.assert_array_equal(initial.act, state.act)
    np.testing.assert_array_equal(initial.act_dot, state.act_dot if order == 2 else 0)
    np.testing.assert_array_equal(initial.ctrl, state.event_ctrl[:, 5])
    after = clock.run(initial, 0.25, **model)
    _reference_check(after, _reference(initial, 0.25, model), dtype)
    np.testing.assert_array_equal(after.ctrl, state.event_ctrl[:, 3])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order', [1, 2])
def test_empty_queue(dtype, order):
    state = _reference_state(dtype, 7, 0)
    model = _model(dtype, order)
    _reference_check(clock.run(state, 0.375, **model), _reference(state, 0.375, model), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order', [1, 2])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_jitter_history(dtype, order, nenv):
    model = _model(dtype, order)
    current = _reference_state(dtype, nenv, 9)
    rows = np.arange(nenv)
    current.event_time[:] = current.time[:, None] + np.array([9, 1, 4, -1, 12, 4, 17, 6, 0]) / 16
    current.count[:] -= rows % 5
    reference = current
    for step, ticks in enumerate([2, 5, 1, 4, 7, 3]):
        dt = ((ticks + rows % 3) / 16).astype(dtype)
        reset = (step == 2) & (rows % 4 == 1)
        before = [field.copy() for field in current]
        updated = clock.run(current, dt, reset=reset, **model)
        for field, original in zip(current, before, strict=True):
            np.testing.assert_array_equal(field, original)
        reference = _reference(reference, dt, model, reset)
        _reference_check(updated, reference, dtype)
        for field in updated[1:]:
            np.testing.assert_array_equal(field[reset], 0)
        current = updated


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_append_after_compaction(dtype):
    state = _reference_state(dtype, 1, 3)
    state.event_time[0] = [-1, 0.75, np.nan]
    state.count[0] = 2
    model = _model(dtype, 1)
    held = clock.run(state, 0.25, **model)
    _reference_check(held, _reference(state, 0.25, model), dtype)
    held.event_time[0, 1:] = [0.75, 0.5]
    held.event_ctrl[0, 1:] = [[1, 2, 3], [-1, -2, -3]]
    held.count[0] += 2
    _reference_check(clock.run(held, 1, **model), _reference(held, 1, model), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_invalid_input(dtype):
    state = _reference_state(dtype, 1, 1)
    model = _model(dtype, 1)
    with pytest.raises(ValueError, match='timestep'):
        clock.run(state, -1, **model)
    with pytest.raises(ValueError, match='parameters'):
        clock.run(state, 1, tau=np.zeros(3, dtype))
    with pytest.raises(ValueError, match='only one'):
        clock.run(state, 1, **model, **_model(dtype, 2))
    state.event_time.fill(np.inf)
    with pytest.raises(ValueError, match='event time'):
        clock.run(state, 1, **model)
    state.count.fill(2)
    with pytest.raises(ValueError, match='event count'):
        clock.run(state, 1, **model)


def _kernel_state(nenv, offsets):
    rng = np.random.default_rng(170)
    time = np.arange(nenv, dtype=np.float32) / 8
    return reference.IrregularClockState(
        time, *(rng.uniform(-1, 1, (nenv, 3)).astype(np.float32) for _ in range(3)),
        time[:, None] + np.array(offsets, np.float32),
        rng.uniform(-1, 1, (nenv, len(offsets), 3)).astype(np.float32), np.full(nenv, len(offsets), np.int32))


def _kernel_check(actual, expected, unchanged):
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if name not in ('act', 'act_dot'):
            np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32), err_msg=name)
            continue
        np.testing.assert_array_equal(got[unchanged].view(np.uint32), want[unchanged].view(np.uint32))
        error = np.abs(got.astype(float) - want)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(want.astype(float))))
        assert ratio.max() <= 1


@pytest.fixture(params=['nki', 'trn2'])
def advance(request, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.drive_irregular_clock import kernel as device

    launches = 0

    def compiled(kernel, *args):
        nonlocal launches
        folder = tmp_path / str(launches)
        launches += 1
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            outputs, _, counts = compile_program(kernel, args, folder)
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        stats = resources(folder)
        assert counts['COPY_PREDICATED'] and counts['TENSOR_TENSOR']
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    def forbidden(*args):
        raise AssertionError('unexpected simulator fallback')

    if request.param == 'trn2':
        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', forbidden)

    def step(state, dt, order, reset=False, G=1, previous=None):
        if order == 1:
            model = dict(tau=np.array([0.25, 0.5, 1], np.float32))
        else:
            model = dict(omega=np.array([2, 1, 1.5], np.float32), damping=np.array([0.25, 1, 2], np.float32))
        expected = reference.run(state if previous is None else previous, dt, reset=reset, **model)
        before = tuple(field.copy() for field in state)
        if request.param == 'nki':
            with _testing.simulator_only():
                actual = device.run(state, dt, reset=reset, G=G, **model)
        else:
            start = launches
            actual = device.run(state, dt, reset=reset, G=G, launch=compiled, **model)
            assert launches - start == (len(state.time) + 128 * G - 1) // (128 * G)
        for field, original in zip(state, before, strict=True):
            np.testing.assert_array_equal(field, original)
        unchanged = np.broadcast_to(reset, state.time.shape) | ((expected.time == state.time) & (previous is None))
        _kernel_check(actual, expected, unchanged)
        return actual, expected

    return step


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('order', [1, 2])
def test_kernel_intermediate_pulse(advance, order):
    state = _kernel_state(1, [0.75, 0.125])
    for field in (state.ctrl, state.act, state.act_dot):
        field.fill(0)
    state.event_ctrl[0] = [[0, 0, 0], [1, -1, 1]]
    result, _ = advance(state, 1, order)
    assert np.all(result.act != 0) and not result.ctrl.any()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('order', [1, 2])
def test_no_events(advance, order):
    advance(_kernel_state(7, []), 0.375, order, reset=np.arange(7) == 3)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('order', [1, 2])
def test_consumption_and_append(advance, order):
    state = _kernel_state(7, [0.75, 0, -1, 0.75, 0.5, 0, np.nan])
    state.count[:] = 6
    state.event_ctrl[:, -1] = np.nan
    result, _ = advance(state, 0, order)
    np.testing.assert_array_equal(result.count, 3)
    np.testing.assert_array_equal(result.ctrl, state.event_ctrl[:, 5])
    np.testing.assert_array_equal(result.event_ctrl[:, :3], state.event_ctrl[:, [4, 0, 3]])
    result.event_time[:, 3] = result.time + 0.5
    result.event_ctrl[:, 3] = [1, -1, 2]
    result.count[:] += 1
    final, _ = advance(result, 0.5, order)
    np.testing.assert_array_equal(final.count, 2)
    np.testing.assert_array_equal(final.ctrl, result.event_ctrl[:, 3])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('order', [1, 2])
def test_kernel_jitter_history(advance, order):
    state = _kernel_state(129, np.array([9, 1, 4, -1, 12, 4, 17, 6, 0]) / 16)
    rows = np.arange(len(state.time))
    state.count[:] -= rows % 5
    expected = None
    for step, ticks in enumerate([2, 5, 7]):
        dt = ((ticks + rows % 3) / 16).astype(np.float32)
        reset = (step == 1) & (rows % 4 == 1)
        state, expected = advance(state, dt, order, reset, G=2 if step else 1, previous=expected)


@pytest.mark.simulator
def test_invalid_timestamp():
    from neuron_sim.actuation.drives.drive_irregular_clock import kernel as device

    state = _kernel_state(1, [np.inf])
    tau = np.ones(3, np.float32)
    with pytest.raises(ValueError, match='nonfinite event time'):
        device.run(state, 0.25, tau=tau)
    cleared = device.run(state, 0.25, tau=tau, reset=True)
    _kernel_check(cleared, reference.run(state, 0.25, tau=tau, reset=True), np.array([True]))
