"""Compare batched control with individual event calendars in local physics time."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.actuation.core.control_clock.reference import ClockState, control_clock
from tests.support.chip_probe import resources
from tests.constraint.core.test_efc_jac import compile_program


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def initial(nenv, nu, dtype):
    rows = np.arange(nenv)
    period = 1 + (rows + 3) % 7
    return ClockState(period, (rows * 3 + 1) % period, np.zeros((nenv, nu), dtype), rows < 0, rows < 0)


def calendars(action, state, period, active, terminated):
    nenv, steps, _ = action.shape
    ctrl = np.zeros_like(action)
    samples = np.zeros((nenv, steps), bool)
    history = [ClockState(*(np.empty_like(field) for field in state)) for _ in range(steps)]
    for row in range(nenv):
        interval = int(state.period[row])
        now = 0
        deadline = (-int(state.phase[row])) % interval
        events = []
        stopped = False
        for step in range(steps):
            stopped = stopped or terminated[row, step]
            if active[row, step] and not stopped:
                requested = int(period[row, step])
                if deadline > now:
                    deadline += requested - interval
                interval = requested
                if now >= deadline:
                    events.append(step)
                    samples[row, step] = True
                    deadline = now + interval
                now += 1
            if events:
                ctrl[row, step] = action[row, events[-1]]
            snapshot = history[step]
            snapshot.period[row] = interval
            snapshot.phase[row] = (now - deadline) % interval
            snapshot.last[row] = ctrl[row, step]
            snapshot.valid[row] = bool(events)
            snapshot.frozen[row] = stopped
    return ctrl, samples, history


def check_state(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        assert_array_equal(got, want, strict=True)


@pytest.mark.parametrize("nenv,nu", [(1, 2), (7, 3), (129, 5), (7, 0)])
def test_event_calendars(dtype, nenv, nu):
    steps = 37
    action = np.random.default_rng(27).normal(size=(nenv, steps, nu)).astype(dtype)
    start = initial(nenv, nu, dtype)
    rows, time = np.indices((nenv, steps))
    period = 1 + (rows + 3 + 4 * (time >= 10) + 5 * (time >= 19)) % 7
    active = (time + 2 * rows) % 9 > 1
    terminated = (rows % 4 == 0) & (time == 30 - rows % 8)
    ctrl, samples, history = calendars(action, start, period, active, terminated)
    for array in (*start, action, period, active, terminated):
        array.flags.writeable = False
    for ends in ([steps], [2, 5, 10, 11, 18, 23, 31, steps], range(1, steps + 1)):
        state = start
        begin = 0
        for end in ends:
            span = begin if end == begin + 1 else slice(begin, end)
            result = control_clock(
                action[:, span], state, period=period[:, span], active=active[:, span], terminated=terminated[:, span]
            )
            assert_array_equal(result.ctrl, ctrl[:, span], strict=True)
            assert_array_equal(result.accepted, samples[:, span], strict=True)
            check_state(result.state, history[end - 1])
            state = result.state
            begin = end


def test_first_sample_and_hold(dtype):
    action = np.arange(1, 11, dtype=dtype).reshape(1, 10, 1)
    state = initial(1, 1, dtype)
    state.last[:] = -100
    result = control_clock(action, state)
    assert_array_equal(result.accepted.nonzero()[1], [3, 7])
    assert_array_equal(result.ctrl[0, :, 0], [0, 0, 0, 4, 4, 4, 4, 8, 8, 8])
    assert_array_equal(result.state.phase, [3])
    assert_array_equal(result.state.last, [[8]])


def test_reset_preserves_neighbors(dtype):
    state = initial(129, 2, dtype)
    state.phase[:] = 0
    action = np.arange(1, 259, dtype=dtype).reshape(129, 2)
    held = control_clock(action, state).state
    ids = [128, 3, 0]
    stopped = np.ones(129, bool)
    frozen = control_clock(-action, held, terminated=stopped).state
    active = np.ones(129, bool)
    active[3] = False
    result = control_clock(-action, frozen, reset_ids=ids, active=active)
    expected = ClockState(state.period.copy(), 1 % state.period, action.copy(), stopped.copy(), stopped.copy())
    check_state(frozen, expected)
    expected.frozen[ids] = False
    expected.phase[3] = 0
    expected.valid[3] = False
    expected.last[3] = 0
    expected.last[[0, 128]] *= -1
    check_state(result.state, expected)
    assert_array_equal(result.accepted.nonzero()[0], [0, 128])
    assert_array_equal(result.ctrl, expected.last)
    resumed = control_clock(2 * action, result.state)
    assert_array_equal(resumed.accepted.nonzero()[0], [3])
    assert_array_equal(resumed.ctrl[3], 2 * action[3])
    assert_array_equal(frozen.last, action)
    assert frozen.frozen.all()


def test_switch_while_paused_and_overdue(dtype):
    state = initial(1, 1, dtype)
    state.phase[:] = 0
    action = np.arange(1, 9, dtype=dtype).reshape(1, 8, 1)
    paused = control_clock(action[:, :3], state, period=[[4, 4, 1]], active=[[True, True, False]])
    assert_array_equal(paused.state.period, [4])
    assert_array_equal(paused.state.phase, [2])
    result = control_clock(action[:, 3:], paused.state, period=[[2, 4, 4, 4, 4]])
    assert_array_equal(result.ctrl[0, :, 0], [4, 4, 4, 4, 8])
    assert_array_equal(result.accepted.nonzero()[1], [0, 4])


@pytest.mark.parametrize("options,error", [
    ({"period": [0]}, ValueError), ({"period": [1.5]}, ValueError), ({"active": [1]}, ValueError),
    ({"terminated": [[False, True]]}, ValueError), ({"reset_ids": [-1]}, IndexError),
    ({"reset_ids": [1]}, IndexError), ({"reset_ids": [0.5]}, ValueError),
])
def test_invalid_schedule(options, error):
    with pytest.raises(error):
        control_clock(np.ones((1, 2)), initial(1, 2, np.float64), **options)


def _fields(result):
    return result.ctrl, result.accepted, *result.state


def _compare(actual, expected):
    for got, want in zip(_fields(actual), _fields(expected), strict=True):
        np.testing.assert_array_equal(got, want, strict=True)


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.actuation.core.control_clock import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    launches = 0

    def compiled(kernel, *args):
        nonlocal launches
        folder = tmp_path / str(launches)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            outputs, seconds, counts = compile_program(kernel, args, folder)
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert counts['TENSOR_TENSOR'] and counts['COPY_PREDICATED']
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        launches += 1
        return outputs

    def forbidden(*args):
        raise AssertionError('level2 must execute the compiled program')

    if request.param == 'level2':
        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', forbidden)

    def check(action, state, *, G=1, **options):
        expected = control_clock(action, state, **options)
        if request.param == 'level1':
            with _testing.simulator_only():
                actual = device.control_clock(action, state, G=G, **options)
        else:
            before = launches
            actual = device.control_clock(action, state, G=G, launch=compiled, **options)
            batches = (len(action) + 128 * G - 1) // (128 * G)
            assert launches - before == batches * (action.shape[1] if action.ndim == 3 else 1)
        _compare(actual, expected)
        return actual

    return check


def _case(nenv, steps, nu=3):
    rows = np.arange(nenv)
    action = np.random.default_rng(127).normal(size=(nenv, steps, nu)).astype(np.float32)
    period = 2 + rows % 5
    state = ClockState(period, rows % period, -action[:, 0].copy(), rows % 3 == 1, rows % 11 == 9)
    for array in (action, *state):
        array.flags.writeable = False
    return action, state


def test_asynchronous_hold(run):
    action, state = _case(7, 4)
    result = run(action, state)
    np.testing.assert_array_equal(result.accepted[0], [True, False, True, False])
    np.testing.assert_array_equal(result.ctrl[0], action[0, [0, 0, 2, 2]])
    assert not result.ctrl[2, :2].any()


def test_pause_resume_switch(run):
    action, state = _case(1, 4, 1)
    result = run(action, state, period=[[5, 1, 2, 2]], active=[[True, False, True, True]])
    np.testing.assert_array_equal(result.accepted, [[True, False, False, True]])
    np.testing.assert_array_equal(result.ctrl, action[:, [0, 0, 0, 3]])


def test_overdue_and_wide_ticks(run):
    action, state = _case(7, 2)
    limit = np.iinfo(np.int64).max
    phase = np.array([3, 2**21-1, 2**42-1, 2**42, limit-1, 2**24+1, 2**42+3])
    state = state._replace(period=np.full(7, limit), phase=phase)
    period = np.array([3, 2**21+1, 2**42+1, 2**42-1, limit, 2**24+2, 2**42+4])
    result = run(action, state, period=period, G=2)
    np.testing.assert_array_equal(result.accepted[:, 0], [True, False, False, True, False, False, False])


def test_termination_latch_local_reset(run):
    action, state = _case(7, 4)
    stop = np.zeros((7, 2), bool)
    stop[[0, 1, 3], 0] = True
    first = run(action[:, :2], state, terminated=stop, active=np.arange(7) != 1)
    assert not first.accepted[[0, 1, 3]].any()
    second = run(action[:, 2], first.state, reset_ids=[0, 1], active=np.arange(7) != 1)
    assert second.accepted[0] and not second.state.valid[1] and second.state.frozen[3]
    final = run(action[:, 3], second.state)
    assert final.accepted[1] and not final.accepted[3]


def test_zero_width(run):
    action, state = _case(7, 2, 0)
    result = run(action, state, reset_ids=[6], terminated=np.arange(7) == 1)
    assert result.accepted[6, 0] and result.state.frozen[1]


def test_tail_isolation_continuous_commit(run):
    action, state = _case(129, 2, 5)
    changed = state.phase.copy()
    changed[128] = 0
    other = state._replace(phase=changed)
    for step in range(2):
        original = run(action[:, step], state)
        variant = run(action[:, step], other)
        state, other = original.state, variant.state
        for left, right in zip(_fields(original), _fields(variant), strict=True):
            np.testing.assert_array_equal(left[:128], right[:128], strict=True)
        assert not np.array_equal(original.ctrl[128], variant.ctrl[128])


@pytest.mark.simulator
def test_level1_large_batch():
    from neuron_sim.actuation.core.control_clock import kernel as device
    from tests.support import kernel_contract_checks as _testing

    action, state = _case(2049, 7)
    rows, ticks = np.indices(action.shape[:2])
    options = dict(period=1 + (rows + 3 * ticks) % 9, active=(rows + ticks) % 4 != 0,
                   terminated=(rows % 6 == 0) & (ticks == 4))
    expected = control_clock(action, state, **options)
    with _testing.simulator_only():
        actual = device.control_clock(action, state, G=4, **options)
    _compare(actual, expected)
