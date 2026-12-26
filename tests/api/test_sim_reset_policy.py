"""Sim.reset(policy=...): what a reset policy is given, what it may return, and the per-row reset counts.

The policies here are small functions written for the test, so these tests do not depend on ``ns.reset``.
"""

import numpy as np
import pytest

from neuron_sim.errors import FieldError, InvalidTypeError, ShapeError
from neuron_sim.runtime.step_extension import enable, read_state
from neuron_sim.sim import Sim
from tests.runtime.test_step_extension_behaviour import ADVANCE
from tests.runtime.test_step_extension_behaviour import implementations as implementations

# A slider and a hinge with filter actuators (act is part of the state) and one keyframe.
XML = """<mujoco><option gravity="0 0 0" timestep="0.01"/>
<worldbody>
  <body name="cart"><joint type="slide" name="slide" range="-1 1"/><geom mass="1" size="0.1"/>
    <body name="arm" pos="0 0 0.2"><joint type="hinge" name="swing" axis="0 1 0"/><geom mass="1" size="0.05"/>
    </body>
  </body>
</worldbody>
<actuator>
  <general joint="slide" dyntype="filter" dynprm="1"/>
  <general joint="swing" dyntype="filter" dynprm="1"/>
</actuator>
<keyframe><key qpos="0.25 -0.5" qvel="1 2" act="0.5 0.75"/></keyframe>
</mujoco>"""

STATE = ("qpos", "qvel", "act", "ctrl", "time")


class Recording:
    """A policy that records its arguments and returns fixed values for some fields."""

    def __init__(self, **values):
        self.values = values
        self.calls = []

    def __call__(self, sim, env_ids, start, episodes):
        self.calls.append(dict(sim=sim, env_ids=env_ids.copy(), start={k: v.copy() for k, v in start.items()},
                               episodes=episodes.copy(), writable=[v.flags.writeable for v in start.values()]))
        return {name: value[: len(env_ids)] for name, value in self.values.items()}


def seeded(sim, env_ids, start, episodes):
    """Uniform qpos noise drawn from the row and the episode only, so the draw does not depend on the batch."""
    qpos = start["qpos"].copy()
    for index, (row, episode) in enumerate(zip(env_ids.tolist(), episodes.tolist(), strict=False)):
        rng = np.random.default_rng([7, row, episode])
        qpos[index] += rng.uniform(-0.1, 0.1, qpos.shape[1]).astype(qpos.dtype)
    return {"qpos": qpos}


def _sim(nenv=3, device="cpu"):
    sim = Sim(XML, nenv, device=device)
    values = (np.arange(nenv * 2, dtype=sim.dtype).reshape(nenv, 2) + 1) / 10
    sim.write(qpos=values, qvel=-values, act=values / 2, ctrl=values)
    sim.step(2)
    return sim


def _assert_same(actual, expected):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)


def test_policy_is_given_the_rows_the_start_and_the_episodes():
    sim = _sim()
    policy = Recording()
    sim.reset([2, 0], policy=policy)
    call, = policy.calls
    assert call["sim"] is sim
    assert call["env_ids"].dtype.kind == "i"
    np.testing.assert_array_equal(call["env_ids"], [2, 0])
    np.testing.assert_array_equal(call["episodes"], np.ones(2, np.uint32), strict=True)
    start = call["start"]
    assert set(start) == {"qpos", "qvel", "act"}
    np.testing.assert_array_equal(start["qpos"], np.zeros((2, 2), sim.dtype), strict=True)
    np.testing.assert_array_equal(start["qvel"], np.zeros((2, 2), sim.dtype), strict=True)
    np.testing.assert_array_equal(start["act"], np.zeros((2, 2), sim.dtype), strict=True)
    assert call["writable"] == [False, False, False]


def test_start_follows_the_keyframe_and_the_given_qpos_and_qvel():
    sim = _sim()
    policy = Recording()
    sim.reset([1], keyframe=0, policy=policy)
    start = policy.calls[-1]["start"]
    np.testing.assert_array_equal(start["qpos"], np.array([[0.25, -0.5]], sim.dtype), strict=True)
    np.testing.assert_array_equal(start["qvel"], np.array([[1, 2]], sim.dtype), strict=True)
    np.testing.assert_array_equal(start["act"], np.array([[0.5, 0.75]], sim.dtype), strict=True)

    qpos = np.array([[0.3, 0.4]], sim.dtype)
    qvel = np.array([[-1, -2]], sim.dtype)
    sim.reset([1], qpos=qpos, qvel=qvel, policy=policy)
    start = policy.calls[-1]["start"]
    np.testing.assert_array_equal(start["qpos"], qpos, strict=True)
    np.testing.assert_array_equal(start["qvel"], qvel, strict=True)


def test_returned_values_become_the_start_state():
    sim = _sim()
    qpos = np.array([[0.1, 0.2], [0.3, 0.4]], sim.dtype)
    act = np.array([[0.5, 0.6], [0.7, 0.8]], sim.dtype)
    before = sim.read(*STATE)
    sim.reset([0, 2], policy=Recording(qpos=qpos, act=act))
    after = sim.read(*STATE)
    np.testing.assert_array_equal(after["qpos"][[0, 2]], qpos, strict=True)
    np.testing.assert_array_equal(after["act"][[0, 2]], act, strict=True)
    np.testing.assert_array_equal(after["qvel"][[0, 2]], np.zeros((2, 2), sim.dtype), strict=True)
    np.testing.assert_array_equal(after["ctrl"][[0, 2]], np.zeros((2, 2), sim.dtype), strict=True)
    _assert_same({name: value[1] for name, value in after.items()}, {name: value[1] for name, value in before.items()})


def test_a_policy_overrides_the_given_qpos():
    sim = _sim()
    mine = np.array([[0.9, 0.9]], sim.dtype)
    sim.reset([0], qpos=np.array([[0.1, 0.1]], sim.dtype), policy=Recording(qpos=mine))
    np.testing.assert_array_equal(sim.read("qpos")["qpos"][0], mine[0], strict=True)


def test_episodes_count_every_reset_of_each_row():
    sim = _sim()
    policy = Recording()
    sim.reset([0])
    sim.reset([0, 1])
    sim.reset(policy=policy)
    sim.reset([0], policy=policy)
    np.testing.assert_array_equal(policy.calls[0]["episodes"], np.array([3, 2, 1], np.uint32), strict=True)
    np.testing.assert_array_equal(policy.calls[1]["episodes"], np.array([4], np.uint32), strict=True)


def test_a_seeded_policy_gives_the_same_draw_for_the_same_row_and_episode():
    first, second = _sim(), _sim(nenv=5)
    first.reset([1, 2], policy=seeded)
    second.reset([2, 1], policy=seeded)
    np.testing.assert_array_equal(first.read("qpos", env_ids=[1, 2])["qpos"],
                                  second.read("qpos", env_ids=[1, 2])["qpos"], strict=True)
    first.reset([1], policy=seeded)
    assert not np.array_equal(first.read("qpos", env_ids=[1])["qpos"], second.read("qpos", env_ids=[1])["qpos"])


@pytest.mark.parametrize("policy", [object(), "JointUniform", 3])
def test_a_policy_that_is_not_callable_is_refused(policy):
    sim = _sim()
    before = sim.read(*STATE)
    with pytest.raises(InvalidTypeError, match="policy must be callable") as info:
        sim.reset([0], policy=policy)
    assert isinstance(info.value, TypeError)
    _assert_same(sim.read(*STATE), before)


def _returns(value):
    return lambda sim, env_ids, start, episodes: value


@pytest.mark.parametrize("result, error, match", [
    (_returns(None), InvalidTypeError, "dict of arrays"),
    (_returns({"ctrl": np.zeros((1, 2), np.float32)}), FieldError, "only qpos, qvel, act"),
    (_returns({"qpos": np.zeros((1, 2), np.float64)}), InvalidTypeError, "dtype float32"),
    (_returns({"qpos": np.zeros((1, 3), np.float32)}), ShapeError, "shape"),
    (_returns({"act": [[0.0, 0.0]]}), InvalidTypeError, "NumPy array"),
], ids=["not a dict", "other field", "dtype", "shape", "list"])
def test_bad_policy_results_are_refused_and_change_nothing(result, error, match):
    sim = _sim()
    before = sim.read(*STATE)
    with pytest.raises(error, match=match):
        sim.reset([0], policy=result)
    _assert_same(sim.read(*STATE), before)


def test_a_failed_reset_does_not_count():
    sim = _sim()
    with pytest.raises(InvalidTypeError):
        sim.reset([0], policy=_returns(None))
    policy = Recording()
    sim.reset([0], policy=policy)
    np.testing.assert_array_equal(policy.calls[0]["episodes"], np.array([1], np.uint32), strict=True)


def test_reset_without_a_policy_is_unchanged():
    first, second = _sim(), _sim()
    first.reset([0, 2], keyframe=0)
    second.reset([0, 2], keyframe=0, policy=Recording())
    _assert_same(first.read(*STATE), second.read(*STATE))


@pytest.mark.simulator
def test_policy_on_the_simulator_matches_cpu():
    results = []
    for device in ("cpu", "simulator"):
        sim = _sim(nenv=2, device=device)
        sim.reset([1], policy=seeded)
        sim.step()
        results.append(sim.read(*STATE))
    # The simulator kernels round float32 sums in a different order from the NumPy reference, so computed
    # fields agree within float32 tolerance. ctrl is written, not computed, so it must match exactly.
    simulator, cpu = results[1], results[0]
    assert simulator.keys() == cpu.keys()
    for name, value in cpu.items():
        assert simulator[name].dtype == value.dtype, name
        if name == "ctrl":
            np.testing.assert_array_equal(simulator[name], value, strict=True, err_msg=name)
        else:
            np.testing.assert_allclose(simulator[name], value, rtol=1e-4, atol=1e-5, err_msg=name)


@pytest.mark.chip
def test_policy_on_trainium():
    sim = _sim(nenv=2, device="trainium")
    qpos = np.array([[0.2, -0.2]], sim.dtype)
    sim.reset([1], policy=Recording(qpos=qpos))
    np.testing.assert_array_equal(sim.read("qpos", env_ids=[1])["qpos"], qpos, strict=True)


# ------------------------------------------------------------------------------- reset values of topic state


SLIDER = """<mujoco><option timestep="0.5" gravity="0 0 0"/>
<worldbody><body><joint type="slide"/><geom size="0.1" mass="1"/></body></worldbody></mujoco>"""


def _extended(nenv=3):
    sim = Sim(SLIDER, nenv)
    enable(sim, ADVANCE, memory=np.arange(nenv, dtype=sim.dtype)[:, None])
    sim.step(2)
    return sim


def test_set_initial_changes_the_reset_value_of_the_given_rows_only():
    sim = _extended()
    sim._set_initial("memory", np.array([2]), np.array([[7]], sim.dtype))
    sim.reset()
    np.testing.assert_array_equal(read_state(sim)["memory"], np.array([[0], [1], [7]], sim.dtype), strict=True)


def test_set_initial_broadcasts_a_shared_value():
    sim = _extended()
    sim._set_initial("memory", np.array([0, 1]), np.float32(5))
    sim.reset()
    np.testing.assert_array_equal(read_state(sim)["memory"], np.array([[5], [5], [2]], sim.dtype), strict=True)


def test_set_initial_refuses_unknown_names_and_bad_shapes():
    sim = _extended()
    with pytest.raises(FieldError, match="declared extension field"):
        sim._set_initial("qpos", np.array([0]), np.zeros((1, 1), sim.dtype))
    with pytest.raises(ShapeError, match="shape"):
        sim._set_initial("memory", np.array([0, 1]), np.zeros((3, 1), sim.dtype))
    sim.reset()
    np.testing.assert_array_equal(read_state(sim)["memory"], np.array([[0], [1], [2]], sim.dtype), strict=True)


def test_set_initial_does_not_change_a_copy():
    from copy import copy

    sim = _extended()
    other = copy(sim)
    sim._set_initial("memory", np.array([0]), np.array([[9]], sim.dtype))
    assert other._step_initial["memory"][0, 0] == 0
