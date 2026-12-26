"""Compare a single Data frame to scalar rows from public full-batch reads."""

import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout
from neuron_sim.sim import Sim
from neuron_sim.io.state.batch_state_view import batch_state_view

MODEL = """
<mujoco>
  <option integrator="Euler"><flag constraint="disable"/></option>
  <worldbody>
    <body><freejoint/><geom size="0.1" mass="1"/></body>
    <body><joint name="pivot"/><geom size="0.2" mass="2"/></body>
  </worldbody>
  <actuator>
    <motor joint="pivot"/>
    <general joint="pivot" dyntype="filter" dynprm="0.1"/>
  </actuator>
</mujoco>
"""
STATE = ("time", "qvel", "ctrl", "qpos", "act", "act_dot")


@pytest.fixture(autouse=True)
def clear_recorder():
    yield
    launcher.set_recorder(None)


def make_sim(nenv, dtype=np.float32):
    sim = Sim(MODEL, nenv=nenv, dtype=dtype)
    state = sim.read("qpos", "qvel", "ctrl", "act", "time")
    rows = np.arange(1, nenv + 1, dtype=dtype) / 256
    state["time"][:] = rows
    state["qpos"][:, 0] = rows
    state["qpos"][:, -1] = -rows
    state["qvel"][:] = rows[:, None] + np.arange(state["qvel"].shape[1]) / 16
    state["ctrl"][:] = np.column_stack((-rows, 2 * rows))
    state["act"][:, 0] = rows / 2
    sim.write(**state)
    return sim


def reference(sim, fields, ids):
    expected = {}
    for name, full in sim.read(*fields).items():
        order = range(len(full)) if ids is None else ids
        result = np.empty((len(order), *full.shape[1:]), dtype=full.dtype)
        for row, env in enumerate(order):
            result[row] = full[env]
        expected[name] = result
    return expected


def check(snapshot, expected):
    assert list(snapshot) == list(expected)
    for name, values in expected.items():
        np.testing.assert_array_equal(snapshot[name], values, strict=True, err_msg=name)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv, ids", [(1, [0, 0]), (7, range(6, -1, -1)), (129, [128, 0, 127, 4, 128])])
def test_step_snapshots(dtype, nenv, ids):
    sim = make_sim(nenv, dtype)
    before = reference(sim, STATE, ids)
    old = batch_state_view(sim._data, *STATE, nenv=nenv, env_ids=ids)
    check(old, before)
    sim.step()
    after = reference(sim, STATE, ids)
    assert np.all(after["time"] > before["time"])
    check(batch_state_view(sim._data, *STATE, nenv=nenv, env_ids=ids), after)
    check(old, before)
    with pytest.raises(AssertionError, match="time"):
        check(old, after)


@pytest.mark.parametrize("ids, fields", [
    (None, STATE), ([], STATE), ([3], ()), ([5, 2], ("ctrl", "time", "ctrl")),
    (np.array([6, 1, 6], dtype=np.uint32), ("xfrc_applied", "flags", "qvel")),
])
def test_field_selection(ids, fields):
    sim = make_sim(7)
    check(batch_state_view(sim._data, *fields, nenv=7, env_ids=ids), reference(sim, fields, ids))


def test_snapshot_isolation():
    sim = make_sim(7)
    expected = reference(sim, STATE, None)
    snapshot = batch_state_view(sim._data, *STATE, nenv=7)
    for name in STATE:
        assert not np.shares_memory(snapshot[name], getattr(sim._data, name))
    snapshot["ctrl"][:] = 99
    check(sim.read(*STATE), expected)
    sim.write(time=np.zeros(7, dtype=np.float32))
    np.testing.assert_array_equal(snapshot["time"], expected["time"])


def test_no_actuator():
    sim = Sim('<mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody></mujoco>')
    result = batch_state_view(sim._data, *STATE, nenv=1)
    check(result, reference(sim, STATE, None))
    for name in ("ctrl", "act", "act_dot"):
        assert result[name].shape == (1, 0)


@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_padding(nenv):
    sim = make_sim(nenv)
    data, valid = layout.pad(sim._data, 1)
    assert not valid[nenv]
    check(batch_state_view(data, *STATE, nenv=nenv), reference(sim, STATE, None))
    with pytest.raises(IndexError):
        batch_state_view(data, "qpos", nenv=nenv, env_ids=[0, nenv])


@pytest.mark.parametrize("ids, error", [([-1], IndexError), ([7], IndexError), (1, TypeError),
                                       ([[1]], TypeError), ([True], TypeError), ([1.0], TypeError)])
def test_invalid_ids(ids, error):
    sim = make_sim(7)
    with pytest.raises(error):
        batch_state_view(sim._data, "time", nenv=7, env_ids=ids)


@pytest.mark.parametrize("nenv, error", [(-1, ValueError), (8, ValueError), (True, TypeError)])
def test_invalid_logical_count(nenv, error):
    sim = make_sim(7)
    with pytest.raises(error):
        batch_state_view(sim._data, "time", nenv=nenv)


@pytest.mark.parametrize("name", ["nenv", "dtype", "missing"])
def test_invalid_field(name):
    with pytest.raises(ValueError, match="unknown field"):
        batch_state_view(make_sim(1)._data, "time", name, nenv=1, env_ids=[])


@pytest.mark.parametrize("wrong", ["axis", "width"])
def test_detect_corrupt_qvel(wrong):
    sim = make_sim(7)
    snapshot = batch_state_view(sim._data, *STATE, nenv=7)
    snapshot["qvel"] = snapshot["qvel"].T if wrong == "axis" else snapshot["qpos"]
    with pytest.raises(AssertionError, match="qvel"):
        check(snapshot, reference(sim, STATE, None))
