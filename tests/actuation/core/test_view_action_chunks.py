"""Scalar timeline checks for batch control execution.

Replay raw timeline requests on both execution levels, including undo state.
"""

from contextlib import nullcontext

import numpy as np
import pytest

from neuron_sim.actuation.core.view_action_chunks.reference import ActionChunks, view_action_chunks
from neuron_sim.actuation.core.view_action_chunks import reference as numpy_ref
from tests.support.birsim_launch import birsim_launch as _compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(batch, times, timelines):
    dtype = batch.ctrl.dtype.type
    now = np.array(times, dtype=dtype)
    view = view_action_chunks(batch, now)
    expected = np.zeros((len(times), batch.ctrl.shape[2]), dtype)
    index = np.full(len(times), -1, np.intp)
    completed = np.zeros(len(times), np.intp)
    remaining = np.zeros(len(times), dtype)
    progress = np.zeros(len(times), dtype)
    for env, intervals in enumerate(timelines):
        assert batch.length[env] == len(intervals)
        for slot, (begin, end, action) in enumerate(intervals):
            assert batch.start[env, slot] == dtype(begin)
            assert batch.end[env, slot] == dtype(end)
            np.testing.assert_array_equal(batch.ctrl[env, slot], np.asarray(action, dtype=dtype))
            if end <= times[env]:
                completed[env] += 1
            if begin <= times[env] < end:
                index[env] = slot
                expected[env] = action
                remaining[env] = end - times[env]
                progress[env] = (times[env] - begin) / (end - begin)
    np.testing.assert_array_equal(batch.time, now, strict=True)
    for actual, reference in zip(view, (expected, index >= 0, index, completed, remaining, progress), strict=True):
        np.testing.assert_array_equal(actual, reference, strict=True)
    return view


@pytest.fixture
def plan(dtype):
    batch = ActionChunks(1, 6, 1, dtype)
    batch.replace([0], [1], np.array([[[10], [20], [30]]], dtype), [[2, 3, 1]])
    return batch


ORIGINAL = [(1, 3, [10]), (3, 6, [20]), (6, 7, [30])]


@pytest.mark.parametrize("capacity", [0, 4])
def test_empty(dtype, capacity):
    batch = ActionChunks(2, capacity, 3, dtype)
    batch.cancel([])
    batch.cancel([1])
    check(batch, [0, 42], [[], []])


def test_endpoints_and_repeated_time(plan, dtype):
    before = np.nextafter(dtype(3), dtype(0)).item()
    after = np.nextafter(dtype(3), dtype(4)).item()
    for time in [0, 1, 1.5, before, 3, 3, after, 4, 6, 7, 100]:
        check(plan, [time], [ORIGINAL])


def test_jump_across_segments(plan):
    check(plan, [1.25], [ORIGINAL])
    check(plan, [6.5], [ORIGINAL])
    check(plan, [90], [ORIGINAL])


def test_replace_preserves_executed_prefix(plan, dtype):
    old = check(plan, [4], [ORIGINAL])
    replacement = np.array([[[-5], [-9]]], dtype)
    plan.replace([0], [4], replacement, [[0.5, 2]])
    replacement.fill(99)
    changed = [(1, 3, [10]), (3, 4, [20]), (4, 4.5, [-5]), (4.5, 6.5, [-9])]
    for time in [4, 4.25, 4.5, 6, 6.5]:
        check(plan, [time], [changed])
    np.testing.assert_array_equal(old.ctrl, [[20]])
    with pytest.raises(ValueError):
        plan.undo([0])
    check(plan, [7], [changed])


def test_future_edit_and_undo_at_cut(plan, dtype):
    check(plan, [2], [ORIGINAL])
    plan.replace([0], [6], np.array([[[77]]], dtype), [[4]])
    changed = ORIGINAL[:2] + [(6, 10, [77])]
    check(plan, [5], [changed])
    check(plan, [6], [changed])
    plan.undo([0])
    check(plan, [6], [ORIGINAL])
    with pytest.raises(ValueError):
        plan.undo([0])


def test_repeated_edit_and_cancel_do_not_restart(plan, dtype):
    check(plan, [3.5], [ORIGINAL])
    plan.replace([0], [5], np.array([[[40]]], dtype), [[3]])
    first = [(1, 3, [10]), (3, 5, [20]), (5, 8, [40])]
    check(plan, [4], [first])
    plan.replace([0], [4], np.array([[[50]]], dtype), [[1]])
    check(plan, [4], [[(1, 3, [10]), (3, 4, [20]), (4, 5, [50])]])
    plan.undo([0])
    check(plan, [5.5], [first])
    plan.cancel([0])
    check(plan, [6], [first[:2] + [(5, 5.5, [40])]])
    with pytest.raises(ValueError):
        plan.undo([0])


@pytest.mark.parametrize(
    ("time", "prefix"), [(0, []), (3, ORIGINAL[:1]), (5, ORIGINAL[:1] + [(3, 5, [20])]), (9, ORIGINAL)]
)
def test_cancel_and_restore(plan, time, prefix):
    check(plan, [time], [ORIGINAL])
    plan.cancel([0])
    check(plan, [time], [prefix])
    plan.undo([0])
    check(plan, [time], [ORIGINAL])


def test_gap_after_exhaustion(plan, dtype):
    check(plan, [8], [ORIGINAL])
    plan.replace([0], [10], np.array([[[1]]], dtype), [[2]])
    for time in [8, 9, 10, 11, 12]:
        check(plan, [time], [ORIGINAL + [(10, 12, [1])]])


def test_zero_width_and_rounding(dtype):
    batch = ActionChunks(1, 2, 0, dtype)
    batch.replace([0], [0.1], np.empty((1, 2, 0), dtype), [[0.2, 0.3]])
    first = dtype(0.1)
    middle = first + dtype(0.2)
    last = middle + dtype(0.3)
    for time in [first, middle, last]:
        check(batch, [time], [[(first, middle, []), (middle, last, [])]])


@pytest.mark.parametrize("nenv", [7, 129])
def test_async_edits_resets_and_new_episode(dtype, nenv):
    batch = ActionChunks(nenv, 5, 2, dtype)
    ids = np.random.default_rng(36).permutation(nenv)
    timelines = []
    for env in range(nenv):
        origin = env % 4
        edges = [origin, origin + 1, origin + 3 + env % 3, origin + 6 + env % 3]
        timelines.append([(edges[slot], edges[slot + 1], [env + 0.25, -slot]) for slot in range(3)])
    values = np.array([[action for _, _, action in timelines[env]] for env in ids], dtype)
    batch.replace(ids, ids % 4, values, np.column_stack((np.ones(nenv), 2 + ids % 3, np.full(nenv, 3))))
    times = [env % 9 * 0.5 for env in range(nenv)]
    check(batch, times, timelines)
    selected = [nenv - 1, 0, nenv - 2]
    batch.replace(selected, [5] * 3, np.array([[[10, env]] for env in selected], dtype), [[3]] * 3)
    originals = timelines.copy()
    for env in selected:
        prefix = [(begin, min(end, 5), action) for begin, end, action in timelines[env] if begin < 5]
        timelines[env] = prefix + [(5, 8, [10, env])]
    check(batch, times, timelines)
    batch.undo([0])
    timelines[0] = originals[0]
    check(batch, [5.5] * nenv, timelines)
    reset = [nenv - 1, 2]
    batch.reset(reset)
    times = [6.5] * nenv
    for env in reset:
        times[env] = 0
        timelines[env] = []
        assert not batch.ctrl[env].any() and not batch.start[env].any() and not batch.end[env].any()
    with pytest.raises(ValueError):
        batch.undo(reset)
    check(batch, times, timelines)
    batch.replace([nenv - 1], [0], np.array([[[-7, 9]]], dtype), [[1]])
    timelines[-1] = [(0, 1, [-7, 9])]
    check(batch, times, timelines)


def test_reject_replay_and_overflow_atomically(dtype):
    batch = ActionChunks(2, 2, 1, dtype)
    values = np.array([[[4]], [[8]]], dtype)
    batch.replace([0, 1], [0, 1], values, [[4], [5]])
    timelines = [[(0, 4, [4])], [(1, 6, [8])]]
    check(batch, [0, 3], timelines)
    with pytest.raises(ValueError):
        batch.replace([0, 1], [0, 2], values, [[1], [1]])
    with pytest.raises(ValueError):
        batch.replace([0, 1], [0, 3], values.repeat(2, axis=1), [[1, 1], [1, 1]])
    with pytest.raises(ValueError):
        view_action_chunks(batch, [5, 2])
    with pytest.raises(ValueError):
        batch.undo([0, 1])
    check(batch, [0, 3], timelines)
    batch.undo([0])
    check(batch, [0, 3], [[], timelines[1]])


@pytest.mark.parametrize("duration", [0, -1, np.inf, np.nan, 1e-30])
def test_invalid_duration(plan, dtype, duration):
    with pytest.raises(ValueError):
        plan.replace([0], [2], np.ones((1, 1, 1), dtype), [[duration]])
    check(plan, [2], [ORIGINAL])


def test_invalid_selection_and_nonfinite_inputs(plan, dtype):
    with pytest.raises(IndexError):
        plan.reset([-1])
    with pytest.raises(ValueError):
        plan.cancel([0, 0])
    with pytest.raises(ValueError):
        view_action_chunks(plan, [np.nan])
    with pytest.raises(ValueError):
        plan.replace([0], [np.inf], np.zeros((1, 1, 1), dtype), [[1]])
    with pytest.raises(ValueError):
        plan.replace([0], [0], np.full((1, 1, 1), np.nan, dtype), [[1]])
    check(plan, [1], [ORIGINAL])


equal = np.testing.assert_array_equal


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator), pytest.param('trn2', marks=pytest.mark.compiled)])
def program(request, tmp_path_factory):
    from neuron_sim.actuation.core.view_action_chunks import kernel as device

    cache = {}

    def get(capacity, nu):
        key = capacity, nu
        if key not in cache:
            kernel = device.build(capacity=capacity, nu=nu)
            if request.param == 'trn2':
                kernel.simulate_batch = _compiled(kernel, tmp_path_factory.mktemp('action_chunks'))
            cache[key] = kernel
        return cache[key]

    return get, request.param


def _check_state(actual, expected):
    for name in ('start', 'end', 'ctrl', 'length', 'time'):
        equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    for row, entry in enumerate(expected._undo):
        if entry is None:
            assert actual.saved_cut[row] == -1 and actual.saved_length[row] == 0
            equal(actual.backup[row], 0.)
        else:
            cut, length, start, end, ctrl = entry
            assert actual.saved_cut[row] == cut and actual.saved_length[row] == length
            saved = actual.backup[row, :len(start)]
            equal(saved[:, 0], start, strict=True)
            equal(saved[:, 1], end, strict=True)
            equal(saved[:, 2:], ctrl, strict=True)


def _check_view(actual, expected):
    for name in expected._fields[:-1]:
        equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    assert actual.progress.dtype == expected.progress.dtype == np.float32
    equal(actual.progress[expected.progress == 0], 0.)
    reference = expected.progress.astype(np.float64)
    delta = abs(actual.progress - reference)
    ratio = delta / (16 * np.finfo(np.float32).eps * (1 + abs(reference)))
    assert ratio.max() <= 1


@pytest.mark.parametrize('scenario,nenv', [
    ('empty', 1), ('zero_capacity', 7), ('jump', 1), ('endpoints', 7), ('repeat', 7),
    ('gap', 7), ('split', 7), ('boundary', 7), ('cancel', 7), ('undo', 7), ('overwrite', 7),
    ('reset', 7), ('full', 7), ('late', 7), ('tail', 129), ('atomic', 129), ('fractional', 7),
    ('zero_width', 1), ('rounded', 7), ('shuffled', 129),
])
def test_timeline(program, scenario, nenv):
    from neuron_sim.actuation.core.view_action_chunks import kernel as device
    from tests.support import kernel_contract_checks as _testing

    get, level = program
    capacity, nu = {'zero_capacity': (0, 1), 'zero_width': (2, 0)}.get(scenario, (5, 2))
    actual = device.ActionChunks(nenv, capacity, nu)
    actual.kernel = get(capacity, nu)
    expected = numpy_ref.ActionChunks(nenv, capacity, nu)
    rows = np.arange(nenv)
    subset = rows[::-2]

    def run(operation, *args, reject=False):
        if operation == 'view':
            expect, execute = numpy_ref.view_action_chunks, device.view_action_chunks
            ref_args, device_args = (expected, *args), (actual, *args)
        else:
            expect, execute = getattr(expected, operation), getattr(actual, operation)
            ref_args = device_args = args
        with pytest.raises(ValueError) if reject else nullcontext():
            reference = expect(*ref_args)
        with _testing.simulator_only() if level == 'nki' else nullcontext():
            with pytest.raises(ValueError) if reject else nullcontext():
                result = execute(*device_args)
        _check_state(actual, expected)
        if not reject and operation == 'view':
            _check_view(result, reference)
            return result

    def view(time, **kwargs):
        return run('view', np.broadcast_to(np.asarray(time, np.float32), (nenv,)), **kwargs)

    def replace(ids, cut, spans, sign=1, **kwargs):
        durations = np.broadcast_to(np.asarray(spans, np.float32), (len(ids), len(spans)))
        values = 100 * ids[:, None, None] + 10 * np.arange(len(spans))[None, :, None] + np.arange(nu) + 1
        run('replace', ids, np.broadcast_to(cut, ids.shape), (values * sign).astype(np.float32), durations, **kwargs)

    if scenario in ('empty', 'zero_capacity'):
        run('cancel', subset)
        run('undo', subset)
        view(rows + 1)
        return
    if scenario == 'fractional':
        replace(rows, rows / 10, [.1, .2, .3, .4])
        view(rows / 10 + .384)
        return
    if scenario == 'zero_width':
        replace(rows, .1, [.2, .3])
        view(np.float32(.1) + np.float32(.2))
        return
    if scenario == 'shuffled':
        rng = np.random.default_rng(136)
        ids = rng.permutation(rows)
        values = rng.standard_normal((nenv, 4, nu), dtype=np.float32)
        spans = rng.uniform(.25, 2, (nenv, 4)).astype(np.float32)
        run('replace', ids, ids % 3, values, spans)
        view(rows % 3 + .125)
        replace(ids[:80], ids[:80] % 3 + .75, [.4], -1)
        view(rows % 3 + .875)
        return
    replace(rows, 1, [2, 3, 1])
    if scenario == 'jump':
        view(1.25)
        view(6.5)
        view(99)
    elif scenario == 'endpoints':
        edge = np.float32(3)
        view([0, 1, np.nextafter(edge, 0), edge, np.nextafter(edge, 4), 6, 7])
    elif scenario == 'repeat':
        snapshot = view(4.7)
        view(4.7)
        run('reset', rows)
        equal(snapshot.ctrl[:, 0], 100 * rows + 11)
    elif scenario == 'gap':
        replace(subset, 10, [2])
        view(8)
        view(10)
    elif scenario in ('split', 'boundary'):
        view(2)
        replace(subset, 4 if scenario == 'split' else 3, [1, 2], -1)
        view([2.5, 3, 3.5, 4, 4.5, 5, 6])
    elif scenario == 'cancel':
        view(rows + .25)
        run('cancel', subset)
        view(rows + .25)
        run('undo', subset)
        view(rows + .5)
    elif scenario in ('undo', 'overwrite'):
        replace(subset, 4, [1, 2], -1)
        if scenario == 'overwrite':
            replace(subset, 5, [3])
        view(4)
        run('undo', subset)
        run('undo', subset, reject=True)
        view(5.5)
    elif scenario == 'reset':
        view(2)
        replace(rows, 4, [1], -1)
        run('reset', subset)
        run('undo', rows[1::2])
        replace(subset, 0, [2], -1)
        view(np.where(rows % 2, 3.5, .5))
    elif scenario == 'full':
        replace(rows, 7, [1, 2])
        replace(subset, 9, [1], reject=True)
        view(9)
    elif scenario == 'late':
        view(2)
        run('undo', subset, reject=True)
        replace(rows, 1, [1], reject=True)
        view(1, reject=True)
        view(3)
    elif scenario == 'tail':
        replace(subset, 1 + subset % 8, [1, 2], -1)
        view(rows % 9 + .375)
        run('reset', [128, 1, 64])
        view(np.where(np.isin(rows, [128, 1, 64]), 0, rows % 9 + .625))
    elif scenario == 'atomic':
        replace(rows, np.where(rows == 128, 7, 1), [1, 2, 3], reject=True)
        run('undo', rows)
        view(2)
    elif scenario == 'rounded':
        replace(rows, np.where(rows == 2, 2**25, 1), [1], reject=True)
        view(2)
