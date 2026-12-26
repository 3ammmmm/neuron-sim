"""Control decisions against tick-indexed events and the public batched joint backend."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.envs.backend_control_cycle import BackendControlCycle
from neuron_sim.envs.joint_backend import JointBackend
from tests.support.cases.decimation_terminal_reference import scenario
from tests.support.cases.joint_backend_scenarios import DT, MODEL


@pytest.mark.parametrize('period', [1, 3, 4, 5])
@pytest.mark.parametrize('size', [7, 129])
@pytest.mark.parametrize('shuffle', [False, True])
def test_terminal_events(period, size, shuffle):
    logical = np.arange(size)
    if shuffle:
        logical = np.random.default_rng(1212).permutation(logical)
    _, actions, events = scenario(logical, period)
    cycle = BackendControlCycle(size, period)
    for event in events:
        rows = np.flatnonzero(event.sample)
        equal(cycle.due, rows)
        ids = logical * actions.shape[1] + event.count - 1
        submission = cycle.begin_step(ids[rows])
        equal(submission.submit, event.sample)
        equal(submission.action_ids, ids)
        equal(actions[np.arange(size), submission.action_ids % actions.shape[1]], event.advanced.ctrl[:, 0])
        selection = cycle.finish_step(event.terminal)
        completed = event.advanced.elapsed % period == 0
        equal(selection.completed, completed)
        equal(selection.terminal, event.terminal)
        equal(selection.publish, completed | event.terminal)
        state = cycle.export_state()
        equal(state.consumed, event.count)
        equal(state.held, np.where(completed | event.terminal, -1, ids))
        equal(state.remaining, np.where(event.terminal, 0, -event.advanced.elapsed % period))


@pytest.mark.parametrize('cut', [1, 3, 4, 5, 6, 7])
def test_restore_mixed_phases(cut):
    periods = np.array([5, 1, 3, 4, 3, 5, 4])
    rows = np.arange(len(periods))
    cycle = BackendControlCycle(len(rows), periods)
    for tick in range(16):
        if tick == cut:
            saved = cycle.export_state()
            cycle.reset()
            cycle = BackendControlCycle(len(rows), periods)
            cycle.restore_state(saved)
            saved.held.fill(-1)
            saved.remaining.fill(0)
            saved.consumed.fill(0)
            saved.periods.fill(1)
        index, offset = np.divmod(tick, periods)
        ids = 100 * rows + index
        sample = offset == 0
        submission = cycle.begin_step(ids[sample])
        equal(submission.submit, sample)
        equal(submission.action_ids, ids)
        equal(cycle.finish_step().publish, offset == periods - 1)
        state = cycle.export_state()
        equal(state.remaining, periods - offset - 1)
        equal(state.consumed, index + 1)


@pytest.mark.parametrize('ids', [[5, 1, 5], [1, 5], [], None])
def test_reset_during_hold(ids):
    cycle = BackendControlCycle(7, 4)
    original = np.arange(7)
    cycle.begin_step(original)
    cycle.finish_step()
    before = cycle.export_state()
    selected = np.ones(7, bool) if ids is None else np.isin(original, ids)
    equal(cycle.reset(ids), selected)
    equal(cycle.due, np.flatnonzero(selected))
    equal(cycle.export_state().held, np.where(selected, -1, original))
    equal(before.held, original)
    equal(before.remaining, np.full(7, 3))
    for tick in range(4):
        elapsed = np.where(selected, tick, tick + 1)
        expected = original + 10 * (selected + elapsed // 4)
        sample = elapsed % 4 == 0
        submission = cycle.begin_step(expected[sample])
        equal(submission.action_ids, expected)
        equal(submission.submit, sample)
        equal(cycle.finish_step().publish, elapsed % 4 == 3)


def test_staged_action_and_published_clock():
    api = JointBackend(MODEL, nenv=1, device='reference')
    cycle = BackendControlCycle(1, 3)
    controls = np.array([[1], [-2], [4]], np.float32)
    api.set_control(controls[:1])
    for tick in range(6):
        index, offset = divmod(tick, 3)
        submission = cycle.begin_step([index] if offset == 0 else [])
        if submission.submit[0]:
            equal(api.ctrl, controls[submission.action_ids])
            api.write_data_to_sim()
            api.set_control(controls[index + 1:index + 2])
        api.step()
        equal(api.sim.read('ctrl')['ctrl'], controls[[index]])
        equal(api.time, [index * 3 * DT])
        if cycle.finish_step().publish[0]:
            api.refresh()
        equal(api.time, [(tick + 1) // 3 * 3 * DT])
    equal(api.joint_vel, [[-3 * DT]])


def test_tick_protocol_and_retry():
    cycle = BackendControlCycle(2, 3)
    initial = cycle.export_state()
    with pytest.raises(RuntimeError):
        cycle.finish_step()
    with pytest.raises(ValueError):
        cycle.begin_step([1])
    actions = np.array([42, 7])
    submission = cycle.begin_step(actions)
    actions.fill(0)
    submission.action_ids.fill(0)
    for operation in (cycle.begin_step, cycle.reset, cycle.export_state, lambda: cycle.restore_state(initial)):
        with pytest.raises(RuntimeError):
            operation()
    with pytest.raises(ValueError):
        cycle.finish_step([1, 0])
    ended = np.array([True, False])
    selection = cycle.finish_step(ended)
    ended.fill(False)
    equal(selection.publish, [True, False])
    with pytest.raises(ValueError):
        cycle.begin_step([8, 9])
    equal(cycle.begin_step([8]).action_ids, [8, 7])
    cycle.finish_step()
    equal(cycle.export_state().consumed, [2, 1])


@pytest.mark.parametrize('periods', [0, -1, 1.5, True, [True, 3], [3], [2, 0], [[2, 1]]])
def test_invalid_decimation(periods):
    with pytest.raises(ValueError):
        BackendControlCycle(2, periods)


@pytest.mark.parametrize('rows', [[0, -1], [0, 2], [0.5], [True], [[0]]])
def test_invalid_reset_is_atomic(rows):
    cycle = BackendControlCycle(2, 3)
    cycle.begin_step([9, 12])
    cycle.finish_step()
    with pytest.raises(ValueError):
        cycle.reset(rows)
    equal(cycle.begin_step().action_ids, [9, 12])


@pytest.mark.parametrize('field,value', [('held', -1), ('remaining', 3), ('periods', 4), ('consumed', 0)])
def test_invalid_snapshot_is_atomic(field, value):
    cycle = BackendControlCycle(2, 3)
    cycle.begin_step([9, 12])
    cycle.finish_step()
    saved = cycle.export_state()
    getattr(saved, field)[1] = value
    with pytest.raises(ValueError):
        cycle.restore_state(saved)
    equal(cycle.begin_step().action_ids, [9, 12])
