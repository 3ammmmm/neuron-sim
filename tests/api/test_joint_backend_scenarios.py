"""Control decimation, visibility and selective scene edits on both public devices."""

import numpy as np
import pytest

from tests.support.cases.joint_backend_scenarios import DT, ArticulationReplay


def _rows(nenv):
    return np.arange(1, nenv + 1, dtype=np.float32)[:, None] / 16


@pytest.mark.parametrize("device", ["reference", pytest.param("sim", marks=pytest.mark.simulator)])
@pytest.mark.parametrize("nenv,intervals", [(1, (1, 3)), (7, (3, 2)), (129, (2, 2))])
def test_decimated_actions(device, nenv, intervals):
    replay = ArticulationReplay(nenv, device)
    action = _rows(nenv)
    replay.stage(action)
    replay.control(intervals[0], pending=-2 * action)
    first = replay.backend.joint_pos
    replay.control(intervals[1], pending=np.zeros_like(action))
    np.testing.assert_array_equal(replay.backend.time, np.full(nenv, sum(intervals) * DT, np.float32), strict=True)
    np.testing.assert_array_equal(replay.backend.joint_vel, DT * (intervals[0] - 2 * intervals[1]) * action)
    np.testing.assert_array_equal(first, DT**2 * (intervals[0] * (intervals[0] + 1) // 2) * action)


@pytest.mark.parametrize("device", ["reference", pytest.param("sim", marks=pytest.mark.simulator)])
@pytest.mark.parametrize("nenv,ids", [(7, [5, 1]), (129, [128, 0, 127])])
def test_scene_write_and_partial_reset(device, nenv, ids):
    replay = ArticulationReplay(nenv, device)
    action = _rows(nenv)
    replay.stage(action)
    replay.control(2, pending=-action)
    values = _rows(len(ids))
    replay.scene(ids, -values, 2 * values)
    replay.refresh()
    replay.control(1, submit=False)
    replay.scene(ids, 3 * values, -values, reset=True)
    replay.refresh()
    replay.refresh()
    replay.control(2, submit=False)
    replay.control(2)
    ticks = np.full(nenv, 7, np.float32)
    ticks[ids] = 4
    np.testing.assert_array_equal(replay.backend.time, ticks * DT, strict=True)


@pytest.mark.parametrize("steps", [0, 2])
def test_wrong_substep_count(monkeypatch, steps):
    replay = ArticulationReplay(3, "reference")
    monkeypatch.setattr(replay.backend, "step", lambda: replay.backend.sim.step(n=steps))
    with pytest.raises(AssertionError, match="substep 1 live: time"):
        replay.control(3)


def test_early_readback(monkeypatch):
    replay = ArticulationReplay(3, "reference")
    step = replay.backend.step

    def publish_too_soon():
        step()
        replay.backend.refresh()

    monkeypatch.setattr(replay.backend, "step", publish_too_soon)
    with pytest.raises(AssertionError, match="substep 1 frame: time"):
        replay.control(2)


def test_stale_boundary(monkeypatch):
    replay = ArticulationReplay(3, "reference")
    monkeypatch.setattr(replay.backend, "refresh", lambda: None)
    with pytest.raises(AssertionError, match="refresh frame: time"):
        replay.control(2)


def test_pending_action_leaks(monkeypatch):
    replay = ArticulationReplay(3, "reference")
    replay.stage(_rows(3))
    step = replay.backend.step

    def submit_too_soon():
        replay.backend.write_data_to_sim()
        step()

    monkeypatch.setattr(replay.backend, "step", submit_too_soon)
    with pytest.raises(AssertionError, match="substep 1 live: qpos"):
        replay.control(2, pending=-_rows(3))


def test_neighbor_pollution(monkeypatch):
    replay = ArticulationReplay(3, "reference")
    replay.stage(_rows(3))
    replay.control(2)
    reset = replay.backend.sim.reset

    def reset_neighbor(**kwargs):
        reset(**kwargs)
        reset(env_ids=[2])

    monkeypatch.setattr(replay.backend.sim, "reset", reset_neighbor)
    with pytest.raises(AssertionError, match="reset live: qpos"):
        replay.scene([1], _rows(1), -_rows(1), reset=True)
