"""Exercise the complete transition on both NKI and lowered trn2 programs.

Independent deletion walks for loops and per-environment sleep components.
"""

from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime.flags import bit
from neuron_sim.solver.sleep.sleep_step.static import FIELDS
from neuron_sim.solver.sleep.loop_sleep_transition import reference as numpy_ref
from neuron_sim.solver.sleep.loop_sleep_transition import reference as loop_sleep_transition
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from tests.support import compiled
from tests.support.chip_probe import resources
from tests.solver.sleep.test_sleep_step import batch

KERNEL_IDS = [30, 10, 16777217, 20, 10, 40, 30]
PAIRS = [(2, 0), (1, 0), (4, 3), (1, 2), (0, 1), (0, 2), (0, 2)]
BAD = 1 << bit('BAD_STATE')


def compare(actual, expected):
    for name in expected._fields[1:]:
        equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    worst = 0.
    for spec in FIELDS:
        name = spec.name
        value, ref = getattr(actual.data, name), getattr(expected.data, name)
        if name not in ('xpos', 'xquat', 'qvel', 'qacc_warmstart'):
            equal(value, ref, strict=True, err_msg=name)
            continue
        assert value.dtype == ref.dtype == np.float32 and value.shape == ref.shape
        frozen = ~expected.data.active
        equal(value[frozen].view(np.uint32), ref[frozen].view(np.uint32), err_msg=name)
        finite = np.isfinite(ref)
        equal(value[~finite], ref[~finite])
        error = abs(value[finite].astype(np.float64) - ref[finite]) / (abs(ref[finite].astype(np.float64)) + 1)
        ratio = error.max(initial=0.) / (16 * np.finfo(np.float32).eps)
        assert ratio <= 1, (name, ratio)
        worst = max(worst, ratio)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=[pytest.mark.simulator, pytest.mark.compiled]),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.loop_sleep_transition import kernel as device
    from tests.support import kernel_contract_checks as _testing

    simulate = _conv.Kernel.simulate_batch
    compile_trn2 = compiled.namespace()['compile_trn2']

    def run(model, data, reference, ids, pairs, resident, enabled):
        expected = numpy_ref.run(model, reference, ids, pairs, resident, enabled)
        original = {spec.name: getattr(data, spec.name).copy() for spec in FIELDS}
        batches = []

        def launch(kernel, *args):
            assert kernel.segment == device.BINDING.segment
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            batches.append(kernel.segment)
            if request.param == 'nki':
                outputs = simulate(kernel, *args)
            else:
                folder = tmp_path_factory.mktemp('transition')
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                stats = resources(folder)
                assert neff and stats['neff_bytes'] > 0
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
                assert stats['instructions']['DMA'] == kernel.instructions['DMA']
            for name, value in zip(kernel.output_names, outputs, strict=True):
                host = getattr(expected.data if hasattr(expected.data, name) else expected, name)
                assert value.dtype == (np.float32 if host.dtype == np.float32 else np.int32)
                if host.dtype == bool:
                    assert np.isin(value, (0, 1)).all(), name
            return outputs

        witness = _testing.simulator_only() if request.param == 'nki' else nullcontext()
        with witness, patch.object(_conv.Kernel, 'simulate_batch', launch):
            actual = device.run(model, data, ids, pairs, resident, enabled)
        assert len(batches) == (data.nenv + 127) // 128
        for name, value in original.items():
            equal(getattr(data, name), value)
        compare(actual, expected)
        return actual, expected

    return run


@pytest.fixture(scope='module')
def sequence(execute):
    model, data = batch(np.float32, 129, 6, 5, 1)
    rows = np.arange(data.nenv)
    data.sleeping[:] = True
    data.quiet_time.fill(model.sleep_duration)
    data.body_island.fill(99)
    data.nisland.fill(100)
    data.xpos[..., 1] = rows[:, None]
    data.flags[:] = 1 << 29
    data.flags[4] |= BAD
    data.reset[4:6] = True
    data.fixed[2::7, 1] = True
    data.fixed[3::7, 3:5] = True
    data.attachments[:] = (0, 5)
    data.enabled[6::9] = True
    data.support_xpos[:, 0, 1, 1] = .25
    clocks = rows % 9 >= 7
    data.sleeping[clocks, 3:5] = False
    data.quiet_time[clocks, 3:5] = [.125, .03125]
    data.qacc[8::9, 0, 3:] = [.125, -.25, .375]
    resident = np.zeros((data.nenv, len(KERNEL_IDS)), bool)
    resident[:, 1] = rows % 2 == 0
    resident[:, 4] = ~resident[:, 1]
    resident[:, 2] = rows % 3 != 1
    reference = data
    frames = []
    for frame in range(3):
        enabled = np.zeros_like(resident)
        enabled[:, 3] = (rows + frame) % 3 != 1
        enabled[:, 0] = enabled[:, 3] & (rows % 2 == 0)
        enabled[:, 6] = enabled[:, 3] & (rows % 2 == 1)
        enabled[:, 5] = enabled[:, 3] & (rows % 5 == 1)
        enabled[:, 4] = rows % 4 == 1
        if frame == 1:
            force = np.zeros_like(data.xfrc_applied)
            force[:, 0, 0] = (rows + 1) / 32
            requests = np.zeros_like(data.wake_request)
            requests[:, :2] = True
            data = data.replace(xfrc_applied=force, wake_request=requests)
            reference = reference.replace(xfrc_applied=force.copy(), wake_request=requests.copy())
        actual, expected = execute(model, data, reference, KERNEL_IDS, PAIRS, resident, enabled)
        frames.append(actual)
        data, reference = actual.data, expected.data
    return frames


def test_kernel_close_split_rejoin(sequence):
    equal([frame.data.nisland[0] for frame in sequence], [3, 4, 3])
    equal([frame.closure[0, 2] for frame in sequence], [True, False, True])
    equal(sequence[0].cycle[0], [True, True, True, False, False])
    equal(sequence[1].cycle[0], False)


def test_resident_bridge(sequence):
    equal(sequence[1].loop_active[0], [True, False, False, False, True])
    equal(sequence[1].joint_id[0], [10, -1, -1, -1, 16777217])
    equal(sequence[1].joint_island[0], [0, -1, -1, -1, 2])


def test_parallel_and_duplicate(sequence):
    equal(sequence[0].closure[6], [False, False, True, True, False])
    equal(sequence[0].cycle[6, :4], True)
    equal(sequence[0].resident[:, 0], True)


def test_wake_once(sequence):
    split = sequence[1].data
    equal(split.first_awake[0], [True, True, False, False, False, False])
    equal(split.qvel[0, 0, 0], 1 / 512)
    equal(split.wake_request[0], False)
    equal(split.xfrc_applied[0], 0)
    equal(sequence[2].data.qvel[0, 0, 0], 1 / 512)
    equal(sequence[2].data.first_awake[0, :3], [False, False, True])


def test_independent_history(sequence):
    equal(sequence[0].data.quiet_time[7, 3:5], [.25, .15625])
    equal(sequence[0].data.quiet_time[8, 3:5], .15625)
    equal(sequence[1].data.quiet_time[0, 2:], .34375)
    equal(sequence[1].data.qacc_warmstart[0, 2:], 17)
    equal(sequence[2].data.sleeping[0, 3:], True)


def test_fixed_and_moving_support(sequence):
    equal(sequence[0].joint_island[3, 4], -1)
    equal(sequence[0].joint_active[3, 4], False)
    equal(sequence[0].data.wake[6], [False, False, False, False, False, True])
    equal(sequence[1].data.active[2, 1], False)


def test_held_and_reset(sequence):
    equal(sequence[2].data.body_island[4], 99)
    equal(sequence[2].joint_island[4], -1)
    equal(sequence[2].data.wake_request[4, :2], True)
    equal(sequence[2].data.xfrc_applied[4, 0, 0], 5 / 32)
    equal(sequence[0].data.reset[4:6], [True, False])
    equal(sequence[0].data.qacc_warmstart[5], 0)


def test_tail_isolated(sequence):
    equal(sequence[1].data.qvel[128, 0, 0], 129 / 512)
    equal(sequence[1].data.xpos[128, 0, 1], 128)
    equal(sequence[1].data.valid[[0, 128], 2], [False, True])


@pytest.mark.parametrize('nenv', [1, 4, 128])
def test_fixed_separator(execute, nenv):
    model, data = batch(np.float32, nenv, 3, 2)
    data.fixed[:, 1] = True
    data.sleeping[:, [0, 2]] = True
    rows = np.arange(nenv)
    source = 2 * (rows % 2)
    data.wake_request[rows, source] = True
    data.xfrc_applied[rows, source, 5] = 1.75
    actual, _ = execute(model, data, data, [9, 3], [(2, 1), (0, 1)], True, False)
    equal(actual.joint_island, np.tile([0, 1], (nenv, 1)))
    equal(actual.data.active, data.wake_request)
    equal(actual.data.qvel[rows, source, 5], .4375)


def test_empty_graph(execute):
    model, data = batch(np.float32, 4, 3)
    actual, _ = execute(model, data, data, np.empty(0, int), np.empty((0, 2), int), False, False)
    equal(actual.data.nisland, 3)
    equal(actual.data.quiet_time, model.dt)
    assert actual.cycle.shape == (4, 0)


@pytest.mark.simulator
@pytest.mark.parametrize(('ids', 'pairs', 'mask', 'message'), [
    ([1, 1], [(0, 1), (1, 2)], True, 'conflicting'),
    ([1], [(0, 3)], True, 'in-range'),
    ([1, 2], [(0, 1), (1, 2)], True, 'nedge'),
    ([1], [(0, 1)], 1, 'boolean'),
])
def test_invalid_input(ids, pairs, mask, message):
    from neuron_sim.solver.sleep.loop_sleep_transition import kernel as device

    model, data = batch(np.float32, 4, 3, 1)
    with pytest.raises(ValueError, match=message):
        device.run(model, data, ids, pairs, False, mask)


REFERENCE_IDS = np.array([40, 10, 60, 30, 20, 50, 10, 40])
REFERENCE_PAIRS = np.array([(3, 0), (1, 0), (5, 4), (2, 3), (1, 2), (0, 3), (0, 1), (0, 3)])
ENDS = np.array([(0, 1), (1, 2), (2, 3), (0, 3), (0, 3), (4, 5)], np.int32)
RESIDENT = np.isin(REFERENCE_IDS, [10, 30]) & (np.arange(len(REFERENCE_IDS)) != 6)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def walk(start, edges, fixed):
    seen, todo = set(), [start]
    while todo:
        body = todo.pop()
        if body in seen or body in fixed:
            continue
        seen.add(body)
        for left, right in edges:
            if left == body:
                todo.append(right)
            if right == body:
                todo.append(left)
    return seen


def audit(result, expected):
    for name in sleep_step.BINDING.writes + ('edges', 'valid'):
        equal(getattr(result.data, name), getattr(expected, name), strict=True, err_msg=name)
    for env, mask in enumerate(expected.valid):
        live = np.flatnonzero(mask)
        fixed = set(np.flatnonzero(expected.fixed[env]))
        labels = np.full(expected.fixed.shape[1], -1, np.int32)
        count = 0
        for body in range(len(labels)):
            if body not in fixed and labels[body] < 0:
                labels[list(walk(body, ENDS[live], fixed))] = count
                count += 1
        equal(result.data.body_island[env], labels)
        assert result.data.nisland[env] == count
        for slot, (left, right) in enumerate(ENDS):
            cycle = mask[slot] and right in walk(left, ENDS[live[live != slot]], set())
            closure = mask[slot] and right in walk(left, ENDS[live[live < slot]], set())
            owner = max(labels[left], labels[right]) if mask[slot] else -1
            assert result.joint_id[env, slot] == (10 * (slot + 1) if mask[slot] else -1)
            assert result.resident[env, slot] == (slot in (0, 2))
            assert result.cycle[env, slot] == cycle
            assert result.closure[env, slot] == closure
            assert result.loop_active[env, slot] == (cycle or slot in (0, 2))
            assert result.joint_island[env, slot] == owner
            assert result.joint_active[env, slot] == (mask[slot] and expected.active[env, [left, right]].any())


@pytest.mark.parametrize('nenv', [4, 128, 129])
@pytest.mark.parametrize('reverse', [False, True])
def test_reference_close_split_rejoin(dtype, nenv, reverse):
    model, state = batch(dtype, nenv, 7, 6)
    rows = np.arange(nenv)
    state.body_island.fill(0)
    state.quiet_time[:] = (rows[:, None] % 13 + np.arange(7)) / 128
    state.sleeping[::2, :2] = True
    state.sleeping[1::3, 2:4] = True
    state.sleeping[::4, 4:6] = True
    state.quiet_time[state.sleeping] = model.sleep_duration
    state.fixed[2::5, 0] = True
    state.xpos[..., 1] = rows[:, None]
    order = np.arange(len(REFERENCE_IDS))[::-1] if reverse else np.arange(len(REFERENCE_IDS))
    for frame in range(6):
        phase = (rows + frame) % 4
        enabled = np.zeros((nenv, len(REFERENCE_IDS)), bool)
        enabled[:, 2] = True
        enabled[:, 4] = phase != 2
        enabled[:, 0] = phase == 0
        enabled[:, 7] = (phase == 0) | (phase == 3)
        enabled[:, 5] = (phase == 0) & (rows % 2 == 0)
        enabled[:, 6] = rows % 2 == 1
        valid = np.ones((nenv, 6), bool)
        valid[:, 1] = phase != 2
        valid[:, 3] = (phase == 0) | (phase == 3)
        valid[:, 4] = (phase == 0) & (rows % 2 == 0)
        if frame == 2:
            state.xfrc_applied[::2, 1, 0] = 4
            state.xfrc_applied[1::4, 3, 5] = -2
            state.wake_request[::3, 1] = True
        expected = sleep_step.run(model, state.replace(edges=np.broadcast_to(ENDS, (nenv, 6, 2)), valid=valid))
        result = loop_sleep_transition.run(model, state, REFERENCE_IDS[order], REFERENCE_PAIRS[order],
                                           RESIDENT[order], enabled[:, order])
        audit(result, expected)
        state = result.data
        equal(state.wake[:, 4:], False)
        if frame >= 2:
            equal(state.sleeping[:, 4:], True)


@pytest.mark.parametrize('nenv', [4, 128, 129])
def test_split_load_once_and_mixed_merge(dtype, nenv):
    model, state = batch(dtype, nenv, 4, 3)
    state.sleeping.fill(True)
    state.quiet_time.fill(model.sleep_duration)
    state.qvel.fill(9)
    state.xfrc_applied[:, 0, 0] = np.arange(1, nenv + 1) / 32
    state.wake_request[:, 1] = True

    def step(previous, closed):
        return loop_sleep_transition.run(model, previous, [1, 2, 3], ENDS[:3],
                                         [True, False, True], [False, closed, False]).data

    split = step(state, False)
    equal(split.first_awake[:, :2], True)
    equal(split.sleeping[:, 2:], True)
    equal(split.qacc_warmstart[:, 2:], 17)
    equal(split.qvel[:, 0, 0], np.arange(1, nenv + 1) / 512)
    equal(split.xfrc_applied, 0)
    equal(split.wake_request, False)
    equal(state.xfrc_applied[:, 0, 0], np.arange(1, nenv + 1) / 32)
    equal(state.wake_request[:, 1], True)
    quiet = step(split, False)
    equal(quiet.qvel, split.qvel)
    equal(quiet.quiet_time[:, :2], model.dt)
    equal(quiet.quiet_time[:, 2:], model.sleep_duration)
    joined = step(quiet, True)
    equal(joined.wake, True)
    equal(joined.first_awake[:, :2], False)
    equal(joined.first_awake[:, 2:], True)
    equal(joined.quiet_time, 0)


def test_fixed_support_reset_and_held_events(dtype):
    model, state = batch(dtype, 4, 3, 2)
    state.fixed[:, 1] = True
    state.sleeping[:, [0, 2]] = True
    state.body_island.fill(7)
    state.flags[1] = 1 << bit('BAD_STATE')
    state.reset[1:3] = True
    state.xfrc_applied[:, 0, 0] = 8
    state.wake_request[:, 0] = True
    result = loop_sleep_transition.run(model, state, [1, 2], ENDS[:2], True, False)
    equal(result.joint_island, [[0, 1], [-1, -1], [0, 1], [0, 1]])
    equal(result.joint_active, [[True, False], [False, False], [False, False], [True, False]])
    equal(result.data.body_island[1], 7)
    equal(result.data.xfrc_applied[:, 0, 0], [0, 8, 0, 0])
    equal(result.data.wake_request[:, 0], [False, True, False, False])
    equal(result.data.reset, [False, True, False, False])


def test_per_environment_residency_and_minimum_clock(dtype):
    model, state = batch(dtype, 4, 2, 1)
    state.quiet_time[:] = [0.125, 0.03125]
    resident = np.array([[True, False], [False, True], [False, False], [False, False]])
    enabled = np.array([[False, False], [True, False], [False, True], [False, False]])
    result = loop_sleep_transition.run(model, state, [8, 8], [(0, 1), (1, 0)], resident, enabled)
    equal(result.resident[:, 0], [True, True, False, False])
    equal(result.cycle, False)
    equal(result.closure, False)
    equal(result.joint_id[:, 0], [8, 8, 8, -1])
    equal(result.data.nisland, [1, 1, 1, 2])
    equal(result.data.quiet_time[:3], 0.15625)
    equal(result.data.quiet_time[3], [0.25, 0.15625])


def test_no_declarations(dtype):
    model, state = batch(dtype, 4, 3)
    result = loop_sleep_transition.run(model, state, np.empty(0, int), np.empty((0, 2), int), False, False)
    equal(result.data.nisland, 3)
    equal(result.data.quiet_time, model.dt)
    assert result.joint_island.shape == (4, 0)


@pytest.mark.parametrize(('ids', 'pairs', 'enabled', 'error'), [
    ([1, 1], [(0, 1), (2, 1)], True, 'conflicting'),
    ([1], [(0, 0)], True, 'distinct'),
    ([1], [(0, 3)], True, 'in-range'),
    ([1], [(0, 1)], 1, 'boolean'),
    ([1, 2], [(0, 1), (1, 2)], True, 'nedge'),
    ([-1], [(0, 1)], False, 'nonnegative'),
])
def test_invalid_declarations(ids, pairs, enabled, error):
    model, state = batch(np.float32, 4, 3, 1)
    with pytest.raises(ValueError, match=error):
        loop_sleep_transition.run(model, state, ids, pairs, False, enabled)
