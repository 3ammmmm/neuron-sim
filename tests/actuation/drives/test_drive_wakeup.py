"""Drive pulses, current graph ownership and first active step."""

from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_wakeup import reference as numpy_ref
from neuron_sim.actuation.drives.drive_wakeup.reference import run
from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit
from neuron_sim.types import Model, Option
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.drive_wakeup import kernel as device

    if request.param == 'level1':
        def simulate(*args, **kwargs):
            with _testing.simulator_only():
                return device.run(*args, **kwargs)
        return simulate

    compiler = compiled_support.namespace()
    folders = count()

    def compiled(*args, **kwargs):
        data = device.bind(*args, **kwargs)
        model = device.Spec(args[0].shape[1], args[6].shape[1], args[8].shape[1])
        kernel = device.build(model)

        def batch(*inputs):
            folder = tmp_path / str(next(folders))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            for name, value in zip(kernel.writes, outputs, strict=True):
                if getattr(data, name).dtype == np.bool_:
                    assert value.dtype == np.int32 and ((value == 0) | (value == 1)).all()
            return outputs

        with patch.object(kernel, 'simulate_batch', side_effect=batch) as calls:
            result = kernel.simulate(data)
        assert calls.call_count == (data.nenv + 127) // 128
        return device.unbind(result, model)

    return compiled


def _check(launch, ctrl, enabled, weights, state, edges, valid, reset=False):
    args = (ctrl, state.reference, enabled, weights, state.body_island, state.quiet_time, state.asleep, edges, valid)
    for array in args:
        if isinstance(array, np.ndarray):
            array.setflags(write=False)
    expected = numpy_ref.run(*args, reset=reset)
    actual = launch(*args, reset=reset)
    assert actual._fields == expected._fields
    for name in expected._fields:
        value, target = getattr(actual, name), getattr(expected, name)
        np.testing.assert_array_equal(value, target, strict=True, err_msg=name)
        if value.dtype == np.float32:
            np.testing.assert_array_equal(value.view(np.uint32), target.view(np.uint32), err_msg=name)
    return actual


def _state(nenv, nu, nbody):
    shape = (nenv, nbody)
    return SimpleNamespace(reference=np.zeros((nenv, nu), np.float32), body_island=np.full(shape, 77, np.int64),
                           asleep=np.ones(shape, bool),
                           quiet_time=np.arange(nenv * nbody, dtype=np.float32).reshape(shape) + 0.5)


@pytest.mark.simulator
def test_level1_dispatch_reuses_graph():
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.drive_wakeup import kernel as device

    model = Model(Option(), dict(nu=1, nbody=2, nedge=1), {}, {}, np.float32)
    state = _state(1, 1, 2)
    data = device.bind(np.ones((1, 1), np.float32), state.reference, False, np.array([[True, False]]),
                       state.body_island, state.quiet_time, state.asleep, np.array([[[0, 1]]]), np.array([[False]]))
    kernel = device.build(model)
    with _testing.simulator_only(), patch.object(kernel, 'simulate_batch', wraps=kernel.simulate_batch) as calls:
        first, info = _conv.run_segment(model, data, 'drive_wakeup')
        second, _ = _conv.run_segment(model, first.replace(enabled=~first.enabled, valid=~first.valid), 'drive_wakeup')
    assert info['executed'] == 'simulator' and calls.call_count == 2
    assert not first.active.any() and second.resumed.all()


@pytest.mark.simulator
@pytest.mark.compiled
def test_signed_zero_and_smallest_weight(launch):
    state = _state(1, 3, 3)
    tiny = np.finfo(np.float32).smallest_subnormal
    ctrl = np.array([[tiny, 1, -0.]], np.float32)
    state.quiet_time[0, 2] = -0.
    result = _check(launch, ctrl, True, np.diag(np.array([1, tiny, -1], np.float32)), state,
                    np.empty((1, 0, 2), int), np.empty((1, 0), bool))
    np.testing.assert_array_equal(result.changed, [[1, 1, 0]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_empty_support_and_disabled(launch):
    state = _state(1, 3, 2)
    result = _check(launch, np.array([[4, -3, np.nan]], np.float32), [True, False, False],
                    np.zeros((3, 2), bool), state, np.empty((1, 0, 2), int), np.empty((1, 0), bool))
    np.testing.assert_array_equal(result.reference, [[4, 0, 0]])
    assert not result.changed.any() and not result.active.any()
    np.testing.assert_array_equal(result.quiet_time, state.quiet_time)


@pytest.mark.simulator
@pytest.mark.compiled
def test_shared_and_opposite_weights(launch):
    state = _state(1, 3, 6)
    weights = np.array([[1, -1, 0, -2, 0, 0], [0, 0, 0, 2, 0, 0], [0, 1, 0, 0, 1, 0]], np.float32)
    edges = np.array([[[5, 4], [2, 0], [1, 2], [2, 1], [3, 3]]])
    result = _check(launch, np.array([[1, 1, 0]], np.float32), True, weights, state, edges, np.ones((1, 5), bool))
    np.testing.assert_array_equal(result.body_island, [[0, 0, 0, 1, 2, 2]])
    np.testing.assert_array_equal(result.island_source[0, :, :3], [[1, 1, 0], [0, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.resumed, [[1, 1, 1, 1, 0, 0]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_history_restore(launch):
    state = _state(1, 2, 2)
    ctrl = np.array([[1, 2]], np.float32)
    for frame in range(3):
        support = np.eye(2, dtype=bool)
        support[0, 0] = frame != 0
        state = _check(launch, ctrl, [True, frame != 0], support, state,
                       np.array([[[-1, 99]]]), np.zeros((1, 1), bool))
        np.testing.assert_array_equal(state.changed, [[False, frame == 1]])
        np.testing.assert_array_equal(state.active, [[False, frame > 0]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_reset_and_adjacent(launch):
    state = _state(7, 2, 3)
    state.reference[:] = 1
    reset = np.arange(7) % 3 == 0
    state.reference[reset] = np.nan
    ctrl = np.full((7, 2), np.nextafter(np.float32(1), np.float32(2)), np.float32)
    result = _check(launch, ctrl, [True, False], np.eye(2, 3, dtype=bool), state,
                    np.empty((7, 0, 2), int), np.empty((7, 0), bool), reset)
    np.testing.assert_array_equal(result.wake[:, 0], ~reset)
    np.testing.assert_array_equal(result.reference[reset], ctrl[reset])


@pytest.mark.simulator
@pytest.mark.compiled
def test_no_drives_mixed_merge(launch):
    state = _state(1, 0, 4)
    state.asleep[0, 2] = False
    result = _check(launch, state.reference, True, np.empty((0, 4), bool), state,
                    np.array([[[1, 2], [3, 0]]]), np.ones((1, 2), bool))
    np.testing.assert_array_equal(result.wake, [[0, 1, 1, 0]])
    np.testing.assert_array_equal(result.resumed, [[0, 1, 0, 0]])
    assert result.source.shape == (1, 0, 4)


@pytest.mark.simulator
@pytest.mark.compiled
def test_dynamic_three_frames(launch):
    nenv, nu, nbody = 129, 3, 5
    state = _state(nenv, nu, nbody)
    rng = np.random.default_rng(123)
    for frame in range(3):
        ctrl = rng.integers(-1, 2, size=(nenv, nu)).astype(np.float32)
        weights = rng.choice([0, 0, 0, 1, -1], size=(nenv, nu, nbody)).astype(np.float32)
        enabled = rng.random(ctrl.shape) < 0.6
        edges = rng.integers(nbody, size=(nenv, 4, 2))
        valid = rng.random(edges.shape[:2]) < 0.7
        edges[~valid] = -99
        reset = rng.random(nenv) < 0.1
        reset[-1] = False
        ctrl[-1], enabled[-1], weights[-1] = [2, 0, 0], True, 0
        weights[-1, 0, 0] = 1
        edges[-1] = [[0, 1], [1, 2], [2, 3], [3, 4]]
        valid[-1] = np.arange(4) == frame
        state = _check(launch, ctrl, enabled, weights, state, edges, valid, reset)
        np.testing.assert_array_equal(state.active[-1], np.arange(nbody) <= frame + 1)
        assert state.changed[-1, 0] == (frame == 0)


def _reference_state(dtype, nenv, nbody, pairs):
    edges = np.tile(np.array(pairs, np.int32).reshape(-1, 2), (nenv, 1, 1))
    shape = (nenv, nbody)
    return (np.full(shape, 77, np.int32), np.full(shape, 3, dtype), np.ones(shape, bool),
            edges, np.ones(edges.shape[:2], bool))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_event_table(dtype):
    labels, timers, asleep, edges, valid = _reference_state(dtype, 1, 2, [(1, 0)])
    reference = np.zeros((1, 1), dtype)
    for command, enabled, weight, reset, history, pulse, first in [
        (0, True, 1, False, 0, False, False),
        (2, False, 1, False, 0, False, False),
        (2, True, 0, False, 2, False, False),
        (2, True, 1, False, 2, False, False),
        (-2, True, -1, False, -2, True, True),
        (-2, True, -1, False, -2, False, False),
        (0, True, 1, False, 0, True, False),
        (3, False, 1, True, 3, False, False),
        (3, True, 1, False, 3, False, False),
    ]:
        result = run(np.array([[command]], dtype), reference, enabled, np.array([[weight, 0]], dtype),
                     labels, timers, asleep, edges, valid, reset=reset)
        np.testing.assert_array_equal(result.reference, [[history]])
        np.testing.assert_array_equal(result.changed, [[pulse]])
        np.testing.assert_array_equal(result.source, [[[pulse, False]]])
        np.testing.assert_array_equal(result.wake, [[pulse, pulse]])
        np.testing.assert_array_equal(result.resumed, [[first, first]])
        np.testing.assert_array_equal(result.active, ~asleep | first)
        reference, labels, timers, asleep = result.reference, result.body_island, result.quiet_time, result.asleep


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_drive_is_not_a_bridge(dtype):
    state = _reference_state(dtype, 1, 7, [(2, 1), (0, 2), (4, 3), (6, 5)])
    weights = np.array([[1, -1, 0, 0, -2, 0, 0], [0, 0, 0, 1, 0, 1, 0], [0, 0, 0, -1, 0, 0, 0]], dtype)
    ctrl = np.array([[2, 0, -2]], dtype)
    result = run(ctrl, np.zeros_like(ctrl), True, weights, *state)
    np.testing.assert_array_equal(result.body_island, [[0, 0, 0, 1, 1, 2, 2]])
    expected = np.zeros((1, 3, 7), bool)
    expected[0, 0, :2] = True
    expected[0, 2, 1] = True
    np.testing.assert_array_equal(result.island_source, expected)
    np.testing.assert_array_equal(result.resumed, [[1, 1, 1, 1, 1, 0, 0]])
    np.testing.assert_array_equal(result.quiet_time, [[0, 0, 0, 0, 0, 3, 3]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_selective_reset_and_exact_change(dtype):
    state = _reference_state(dtype, 3, 2, [])
    ctrl = np.full((3, 1), np.nextafter(dtype(1), dtype(2)), dtype)
    reference = np.ones_like(ctrl)
    reference[1] = np.nan
    result = run(ctrl, reference, True, np.array([[True, False]]), *state, reset=[False, True, False])
    np.testing.assert_array_equal(result.wake, [[1, 0], [0, 0], [1, 0]])
    np.testing.assert_array_equal(result.reference, ctrl, strict=True)
    assert not np.shares_memory(result.reference, ctrl)
    again = run(ctrl, result.reference, True, np.array([[True, False]]), *state)
    assert not again.wake.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_split_then_mixed_merge(dtype):
    labels, timers, asleep, edges, valid = _reference_state(dtype, 1, 4, [(0, 1), (1, 2), (2, 3)])
    ctrl = np.ones((1, 1), dtype)
    support = np.array([[True, False, False, False]])
    valid[0, 1] = False
    split = run(ctrl, ctrl * 0, True, support, labels, timers, asleep, edges, valid)
    np.testing.assert_array_equal(split.active, [[1, 1, 0, 0]])
    valid[0] = [False, True, False]
    merged = run(ctrl, split.reference, True, support, split.body_island, split.quiet_time, split.asleep, edges, valid)
    assert not merged.island_source.any()
    np.testing.assert_array_equal(merged.body_island, [[0, 1, 1, 2]])
    np.testing.assert_array_equal(merged.wake, [[0, 1, 1, 0]])
    np.testing.assert_array_equal(merged.resumed, [[0, 0, 1, 0]])
    np.testing.assert_array_equal(merged.active, [[1, 1, 1, 0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_first_step_and_continuation(dtype):
    labels, timers, asleep, edges, valid = _reference_state(dtype, 1, 3, [(0, 1)])
    shape = asleep.shape
    zeros = np.zeros((*shape, 6), dtype)
    quat = np.zeros((*shape, 4), dtype)
    quat[..., 0] = 1
    state = sleep_commit.SleepState(zeros[..., :3], quat, zeros + 9, zeros + 7, asleep)
    fixed, flags = np.zeros(shape, bool), np.zeros(1, np.int32)
    ctrl = np.ones((1, 1), dtype)
    reference = np.zeros_like(ctrl)
    acceleration = zeros.copy()
    acceleration[..., 0] = 2
    for seed, speed, position in [(0, 1, 0.5), (2, 2, 1.5)]:
        result = run(ctrl, reference, True, np.array([[False, True, False]]),
                     labels, timers, state.sleeping, edges, valid)
        warm = sleep_commit.solver_seed(state, result.wake, result.active, fixed, flags)
        np.testing.assert_array_equal(warm[..., 0], [[seed, seed, 0]])
        state = sleep_commit.run(state, acceleration, zeros, np.ones(shape, dtype), np.zeros((*shape, 3, 3), dtype),
                                 0.5, wake=result.wake, active=result.active, fixed=fixed, flags=flags)
        np.testing.assert_array_equal(state.qvel[..., 0], [[speed, speed, 0]])
        np.testing.assert_array_equal(state.xpos[..., 0], [[position, position, 0]])
        np.testing.assert_array_equal(state.sleeping, result.asleep)
        reference, labels, timers = result.reference, result.body_island, result.quiet_time


def _reference(ctrl, reference, enabled, weights, timers, asleep, edges, valid, reset):
    history = reference.copy()
    direct = np.zeros(weights.shape, bool)
    ownership = np.zeros_like(direct)
    labels = np.full(asleep.shape, -1, np.int32)
    pulse = np.zeros_like(asleep)
    remaining = timers.copy()
    for env in range(len(ctrl)):
        for drive, command in enumerate(ctrl[env]):
            if reset[env] or enabled[env, drive]:
                history[env, drive] = command
                if not reset[env] and command != reference[env, drive]:
                    for body in np.flatnonzero(weights[env, drive]):
                        direct[env, drive, body] = True
        neighbors = [set() for _ in asleep[env]]
        for left, right in edges[env, valid[env]]:
            neighbors[left].add(right)
            neighbors[right].add(left)
        island = 0
        for root in range(len(neighbors)):
            if labels[env, root] != -1:
                continue
            group = [root]
            labels[env, root] = island
            for body in group:
                ownership[env, :, island] |= direct[env, :, body]
                for peer in neighbors[body]:
                    if labels[env, peer] == -1:
                        group.append(peer)
                        labels[env, peer] = island
            if ownership[env, :, island].any() or len(set(asleep[env, group])) > 1:
                pulse[env, group] = True
                remaining[env, group] = 0
            island += 1
    active = ~asleep | pulse
    return history, direct.any(axis=2), direct, labels, ownership, pulse, asleep & active, active, ~active, remaining


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_graph_trajectory(dtype, nenv):
    rng = np.random.default_rng(2300 + nenv)
    nbody, nu = 9, 5
    reference = np.zeros((nenv, nu), dtype)
    labels = np.full((nenv, nbody), -1, np.int32)
    asleep = rng.random(labels.shape) < 0.8
    timers = rng.random(labels.shape).astype(dtype)
    for frame in range(12):
        ctrl = reference.copy()
        ctrl[rng.random(ctrl.shape) < 0.3] += dtype(1 if frame % 2 else -2)
        enabled = rng.random(ctrl.shape) < 0.7
        weights = rng.choice([-1, 0, 2], (nenv, nu, nbody), p=[0.08, 0.84, 0.08]).astype(dtype)
        edges = rng.integers(nbody, size=(nenv, 8, 2))
        valid = rng.random(edges.shape[:2]) < 0.5
        edges[~valid] = -99
        reset = rng.random(nenv) < 0.15
        asleep[reset] = True
        timers[reset] = 4
        expected = _reference(ctrl, reference, enabled, weights, timers, asleep, edges, valid, reset)
        inputs = (ctrl, reference, enabled, weights, labels, timers, asleep, edges, valid)
        for field in (*inputs, reset):
            field.setflags(write=False)
        result = run(*inputs, reset=reset)
        for actual, target in zip(result, expected, strict=True):
            np.testing.assert_array_equal(actual, target, strict=True)
        reference, labels, asleep, timers = result.reference, result.body_island, result.asleep, result.quiet_time


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_drives(dtype):
    ctrl = np.empty((1, 0), dtype)
    result = run(ctrl, ctrl, True, np.empty((0, 3), bool), *_reference_state(dtype, 1, 3, []))
    assert result.island_source.shape == (1, 0, 3)
    assert result.asleep.all() and not result.wake.any()
