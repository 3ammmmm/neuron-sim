"""Physical archives and caller-owned action cursors over three float32 reference APIs."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pytest

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.io.checkpoint.state_archive import restore_state, save_state

DT = 1 / 32
MODEL = f"""
<mujoco>
  <option timestep="{DT}" gravity="0 0 0" integrator="Euler"/>
  <worldbody><body name="cart">
    <joint name="slide" type="slide" axis="1 0 0"/>
    <geom type="sphere" size=".1" mass="1" contype="0" conaffinity="0"/>
  </body></worldbody>
  <actuator><general joint="slide" dyntype="filter" dynprm="{DT}"/></actuator>
</mujoco>
"""
FIELDS = ("time", "qpos", "qvel", "act", "ctrl", "qacc_warmstart")


@dataclass
class ActionCursor:
    consumed: np.ndarray
    remaining: np.ndarray
    held: np.ndarray

    def take(self, actions, periods):
        rows = np.flatnonzero(self.remaining == 0)
        self.held[rows, 0] = actions[rows, self.consumed[rows]]
        self.consumed[rows] += 1
        self.remaining[rows] = periods[rows]
        self.remaining -= 1
        return rows


def decimation_reference(initial, actions, periods, steps):
    """Index by absolute tick. A filter with tau=dt applies the previous activation."""
    tick = np.arange(steps)[:, None]
    index = tick // periods
    ctrl = actions[np.arange(len(periods)), index, None]
    acceleration = np.concatenate((initial["act"][None], ctrl[:-1]))
    velocity = initial["qvel"] + DT * acceleration.cumsum(axis=0)
    position = initial["qpos"] + DT * velocity.cumsum(axis=0)
    return {
        "sample": tick % periods == 0,
        "consumed": index + 1,
        "remaining": periods - 1 - tick % periods,
        "ctrl": ctrl,
        "act": ctrl,
        "qacc_warmstart": acceleration,
        "time": initial["time"] + (tick + 1).astype(np.float32) * DT,
        "qvel": velocity,
        "qpos": position,
        "obs": np.concatenate((position, velocity), axis=2),
        "terminated": position[:, :, 0] > 0,
    }


def _make(interface, size):
    if interface is GymBatch:
        return GymBatch(MODEL, size, terminated=lambda state: state["qpos"][:, 0] > 0)
    return interface(MODEL, size)


def _equal(actual, expected, label):
    np.testing.assert_array_equal(actual, expected, strict=True, err_msg=label)


def _step(api, held, local_step):
    if isinstance(api, GymBatch):
        obs, _, terminated, truncated, info = api.step(held.copy())
        _equal(info["elapsed_steps"], np.full(len(held), local_step, np.int64), "wrapper steps")
        assert not truncated.any()
        return obs, terminated
    if isinstance(api, Scene):
        api.set_controls({"cart": held.copy()})
        api.step()
        joint = api.get_entity("cart").get_joint_state()
        obs = np.concatenate((joint["qpos"], joint["qvel"]), axis=1)
    else:
        previous = api.time
        api.set_control(held.copy())
        api.write_data_to_sim()
        api.step()
        _equal(api.time, previous, "before refresh")
        api.refresh()
        _equal(api.time, api.sim.read("time")["time"], "published clock")
        obs = np.concatenate((api.joint_pos, api.joint_vel), axis=1)
    return obs, obs[:, 0] > 0


def _advance(api, cursor, actions, periods, local_step):
    rows = cursor.take(actions, periods)
    sampled = np.zeros(len(periods), bool)
    sampled[rows] = True
    obs, terminated = _step(api, cursor.held, local_step)
    return dict(api.sim.read(*FIELDS), sample=sampled, consumed=cursor.consumed.copy(),
                remaining=cursor.remaining.copy(), obs=obs, terminated=terminated)


def _check(frame, expected, tick):
    for name, value in expected.items():
        _equal(frame[name], value, f"tick {tick} {name}")


def verify_decimation_checkpoint(interface, path, initial, actions, periods, cut, steps, corrupt=None):
    """Save after tick cut, finish uninterrupted, then replay in a fresh wrapper."""
    reference = decimation_reference(initial, actions, periods, steps)
    size = len(periods)
    api = _make(interface, size)
    api.sim.write(**initial)
    cursor = ActionCursor(np.zeros_like(periods), np.zeros_like(periods), np.zeros((size, 1), np.float32))
    trajectory = []
    for tick in range(1, steps + 1):
        frame = _advance(api, cursor, actions, periods, tick)
        _check(frame, {name: values[tick - 1] for name, values in reference.items()}, tick)
        trajectory.append(frame)
        if tick == cut:
            save_state(api.sim, path)
            saved = deepcopy(cursor)

    resumed = _make(interface, size)
    restore_state(resumed.sim, path)
    boundary = trajectory[cut - 1]
    _check(resumed.sim.read(*FIELDS), {name: boundary[name] for name in FIELDS}, cut)
    _equal(saved.held, boundary["ctrl"], "caller held action")
    if isinstance(resumed, JointBackend):
        resumed.refresh()
        _equal(resumed.time, boundary["time"], "restored clock")
        _equal(resumed.joint_pos, boundary["qpos"], "restored position")
        _equal(resumed.joint_vel, boundary["qvel"], "restored velocity")
    if corrupt is not None:
        corrupt(saved)
    for offset, expected in enumerate(trajectory[cut:], 1):
        actual = _advance(resumed, saved, actions, periods, offset)
        _check(actual, expected, cut + offset)


def _scenario(periods, steps):
    rows = np.arange(len(periods))
    deadline = np.choose(rows % 7, [4, 5, 6, 7, 8, 10, steps + 8])
    initial = {
        "time": (1 + rows / 8).astype(np.float32),
        "qpos": ((0.5 - deadline[:, None]) * DT).astype(np.float32),
        "qvel": np.ones((len(rows), 1), np.float32),
        "act": ((rows[:, None] + 1) / 1024).astype(np.float32),
    }
    sequence = np.arange(steps)
    actions = ((rows[:, None] + 2) / 1024 + (-1) ** sequence * (sequence + 1) / 16).astype(np.float32)
    return initial, actions


@pytest.mark.parametrize("interface", [GymBatch, Scene, JointBackend])
@pytest.mark.parametrize("periods,cut", [
    ([4], 1), ([4] * 7, 4), ([3, 5, 4, 3, 4, 5, 3], 3),
    ([3, 5, 4, 3, 4, 5, 3], 5), ([5, 4, 3, 4, 5, 3, 4], 7),
    ([5, 3, 4] * 43, 6),
])
def test_decimation_checkpoint(interface, periods, cut, tmp_path):
    steps = 13
    initial, actions = _scenario(periods, steps)
    verify_decimation_checkpoint(interface, tmp_path / "state", initial, actions, np.array(periods), cut, steps)


def _repeat_action(cursor):
    cursor.consumed[cursor.remaining == 0] -= 1


def _switch_early(cursor):
    cursor.remaining[cursor.remaining > 0] = 0


@pytest.mark.parametrize("corrupt", [_repeat_action, _switch_early])
def test_bad_decimation_cursor(corrupt, tmp_path):
    periods = np.array([3, 5, 4])
    initial, actions = _scenario(periods, 8)
    with pytest.raises(AssertionError, match="tick 4 (ctrl|act)"):
        verify_decimation_checkpoint(GymBatch, tmp_path / "state", initial, actions, periods, 3, 8, corrupt)
