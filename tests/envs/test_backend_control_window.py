"""Check bounded action use and publication against independent row timelines."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.envs.backend_control_window import BackendControlWindow
from neuron_sim.envs.backend_scene_observation import SceneEntity
from neuron_sim.envs.backend_scene_publication import BackendScenePublication
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.io.state.batch_view_step.reference import batch_view_step
from tests.support.cases.joint_backend_scenarios import DT, MODEL


def _reference(periods, ready, advanced, terminal):
    valid = np.zeros_like(advanced)
    completed = np.zeros_like(advanced)
    ended = np.zeros_like(advanced)
    remaining = np.zeros(advanced.shape, np.int64)
    for row in np.flatnonzero(ready):
        ticks = np.flatnonzero(advanced[:, row])[:periods[row]]
        for number, tick in enumerate(ticks, 1):
            valid[tick, row] = True
            if terminal[tick, row] or number == periods[row]:
                ended[tick, row] = terminal[tick, row]
                completed[tick, row] = number == periods[row]
                remaining[:tick, row] = periods[row] - valid[:tick, row].cumsum()
                break
        else:
            raise AssertionError('incomplete reference timeline')
    return valid, completed, ended, remaining


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('period', [1, 4, None])
@pytest.mark.parametrize('stalls', [False, True])
def test_window_timeline(count, period, stalls):
    rows = np.random.default_rng(1253).permutation(count)
    periods = 2 + rows % 4 if period is None else np.full(count, period)
    window = BackendControlWindow(count, periods if period is None else period)
    ticks = np.arange(2 * periods.max() + 2)[:, None]
    advanced = (ticks + rows) % 3 != 0 if stalls else np.ones((len(ticks), count), bool)
    for cycle in range(3):
        ready = rows % 5 != 3 if cycle == 0 else np.ones(count, bool)
        ids = 1000 * cycle + rows
        stop = np.choose(rows % 4, [1, 2, periods, periods + 1])
        if cycle == 1:
            stop[:] = 1
        if cycle == 2:
            stop = periods + 1
        terminal = advanced.cumsum(axis=0) >= stop
        valid, completed, ended, remaining = _reference(periods, ready, advanced, terminal)
        submission = window.begin_window(ids[ready], ready=ready)
        equal(submission.submit, ready, strict=True)
        equal(submission.action_ids, np.where(ready, ids, -1), strict=True)
        equal(window.remaining, periods * ready, strict=True)
        submission.action_ids.fill(-1)
        for tick in range(len(ticks)):
            equal(window.active, ready if tick == 0 else remaining[tick - 1] > 0, strict=True)
            step = window.finish_step(advanced[tick], terminal[tick])
            equal(step.valid, valid[tick], strict=True)
            equal(step.action_ids, np.where(valid[tick], ids, -1), strict=True)
            equal(step.completed, completed[tick], strict=True)
            equal(step.terminal, ended[tick], strict=True)
            equal(step.publish, completed[tick] | ended[tick], strict=True)
            equal(window.remaining, remaining[tick], strict=True)
        assert not window.active.any()


def test_scene_keeps_terminal_frame_while_neighbors_advance():
    backend = JointBackend(MODEL, 4)
    sim = backend.sim
    ready = np.ones(4, bool)
    generation = np.zeros(4, np.int64)
    snapshot = batch_view_step(sim._model, sim._data, nenv=4, frame=np.zeros(4, np.int64), ready=ready)
    scene = BackendScenePublication(snapshot, [SceneEntity('cart', ('time', 'qvel'), (0,))])
    window = BackendControlWindow(4, 4)
    controls = np.arange(1, 5, dtype=np.float32)[:, None]
    submission = window.begin_window([3, 0, 2, 1])
    backend.set_control(controls[submission.action_ids])
    backend.write_data_to_sim()
    backend.set_control(-controls)
    terminal_tick = np.array([1, 3, 4, 5])
    for tick in range(1, 5):
        backend.step()
        frame = np.full(4, tick)
        snapshot = batch_view_step(sim._model, sim._data, nenv=4, frame=frame, ready=ready, previous=snapshot)
        selection = window.finish_step(snapshot.committed, tick >= terminal_tick)
        scene.publish(snapshot, selection, generation=generation, frame=frame)
        result = scene.read()
        last = np.minimum(terminal_tick, 4)
        expected = np.where(tick >= last, last, 0)
        clock = expected.astype(np.float32) * DT
        equal(result.committed, tick == last, strict=True)
        equal(result.frame, expected, strict=True)
        equal(result.values, np.column_stack((clock, clock * np.array([4, 1, 3, 2], np.float32))), strict=True)


def test_empty_and_rejected_windows_do_not_consume():
    window = BackendControlWindow(2, 2)
    assert not window.begin_window([], ready=[False, False]).submit.any()
    for ids in ([1], [1, -1], [True, 2]):
        with pytest.raises(ValueError):
            window.begin_window(ids)
        assert not window.active.any()
    window.begin_window([7, 9])
    window.finish_step([True, True], [True, False])
    with pytest.raises(RuntimeError):
        window.begin_window([10, 11])
    for bad in ([True], [0, 1], [[True, False]]):
        with pytest.raises(ValueError):
            window.finish_step([True, True], bad)
        equal(window.remaining, [0, 1])
    equal(window.finish_step([True, True], [False, False]).action_ids, [-1, 9])


@pytest.mark.parametrize('period', [0, -1, True, 2.5, [3], [1, 0]])
def test_reject_invalid_period(period):
    with pytest.raises(ValueError):
        BackendControlWindow(2, period)
