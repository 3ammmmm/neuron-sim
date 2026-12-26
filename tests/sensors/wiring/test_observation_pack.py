"""Simulation fields and a caller array routed into dense frames through sim.tool, and restored back."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_history import same, scene
from tests.support.cases.sensors_sequence import NENV, drive

ROUTES = (("qpos", 0, 0), ("sensordata", 1, 1), ("sensordata", 4, 2), ("command", 1, 3), ("absent", 0, 4))
WIDTH = 6


def test_observation_pack_tool():
    sim = scene()
    sim.write(**drive(0))
    sim.step()
    command = np.arange(NENV * 2, dtype=np.float32).reshape(NENV, 2)
    actual = sim.tool("observation_pack", routes=ROUTES, width=WIDTH, fields={"command": command}, fill_value=-1)
    fields = {"command": command, **sim.read("qpos", "sensordata")}
    expected = ops.reference("observation_pack")(fields, ROUTES, WIDTH, fill_value=-1)
    same(actual, expected)
    values, valid = expected
    assert valid[:, :4].all() and not valid[:, 4:].any()

    edited = values * 2
    restored = sim.tool("observation_pack", routes=ROUTES, width=WIDTH, fields={"command": command},
                        values=edited, valid=valid)
    same(restored, ops.reference("observation_pack", "observation_unpack")(fields, ROUTES, edited, valid))
