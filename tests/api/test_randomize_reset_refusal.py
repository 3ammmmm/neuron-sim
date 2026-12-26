"""ns.randomize with on_reset=True: a reset whose new episode the dtype cannot hold is refused before
anything is restored."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import randomize
from neuron_sim.errors import InvalidArgumentError

BALL = """
<mujoco>
  <option timestep=".00390625" solver="Newton" iterations="2"><flag island="disable"/></option>
  <default><geom condim="1"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body name="ball" simple="false">
      <joint type="slide" axis="0 0 1"/>
      <inertial mass="2" pos="0 0 0" diaginertia="5 4 3"/>
      <geom name="ball_geom" size=".125"/>
    </body>
  </worldbody>
</mujoco>
"""

NENV = 3


def test_a_reset_with_a_bad_draw_changes_nothing(monkeypatch):
    sim = ns.Sim(BALL, NENV, "cpu", np.float64)
    sim.attach(randomize.Options(mass=(0.8, 1.2), on_reset=True))
    sim.step(5)
    solver = sim.solver("randomize")
    qpos, qvel = sim.read("qpos")["qpos"].copy(), sim.read("qvel")["qvel"].copy()
    counts = sim.reset_counts().copy()
    record = solver.read()
    original = randomize._packed_draw

    def one_row_bad(config, ids, episodes):
        packed = original(config, ids, episodes)
        bad = np.array(packed["randomize_bad"], dtype=bool)
        bad[np.asarray(ids) == 1] = True
        return {**packed, "randomize_bad": bad.astype(np.asarray(packed["randomize_bad"]).dtype)}

    monkeypatch.setattr(randomize, "_packed_draw", one_row_bad)
    with pytest.raises(InvalidArgumentError, match=r"sim\.reset.*env_ids \[1\].*nothing was reset"):
        sim.reset([0, 1])
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], qpos)
    np.testing.assert_array_equal(sim.read("qvel")["qvel"], qvel)
    np.testing.assert_array_equal(sim.reset_counts(), counts)
    after = solver.read()
    for name, value in record.items():
        np.testing.assert_array_equal(after[name], value, err_msg=name)

    monkeypatch.undo()
    sim.reset([0, 1])
    np.testing.assert_array_equal(sim.reset_counts(), counts + np.array([1, 1, 0], counts.dtype))
    episodes = solver.read("episodes")["episodes"]
    np.testing.assert_array_equal(episodes[:2], record["episodes"][:2] + 1)
