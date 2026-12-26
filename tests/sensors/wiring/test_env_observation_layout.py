"""Simulation fields and a caller array packed through sim.tool into flat frames of selected environments."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_history import same, scene
from tests.support.cases.sensors_sequence import NENV, drive

FIELDS = {"joint": ("qpos", 0, 1), "load": ("sensordata", 1, 3), "pad": ("sensordata", 4, 11),
          "goal": ("command", 0, 2)}
GROUPS = {"policy": ("joint", "load", "goal"), "critic": ("pad", "load", "joint", "load")}
ENV_IDS = np.array([3, 0, 5])


def test_env_observation_layout_tool():
    sim = scene()
    sim.write(**drive(0))
    sim.step()
    command = np.linspace(-1, 1, NENV * 2, dtype=np.float32).reshape(NENV, 2)
    env_valid = np.arange(NENV) != 5
    actual = sim.tool("env_observation_layout", fields=FIELDS, groups=GROUPS, sources={"command": command},
                      env_ids=ENV_IDS, env_valid=env_valid, fill_value=-1)
    sources = {**sim.read("qpos", "sensordata"), "command": command}
    expected = ops.reference("env_observation_layout")(sources, FIELDS, GROUPS, env_ids=ENV_IDS, env_valid=env_valid,
                                                       fill_value=-1)
    same(actual, expected)
    edited = expected.flat + 1
    same(actual.restore(sources, edited), expected.restore(sources, edited))
