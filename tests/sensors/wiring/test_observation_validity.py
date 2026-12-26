"""Sensor readings composed with caller timestamps through sim.tool: hold, default and expiry per sensor."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_history import same, scene
from tests.support.cases.sensors_sequence import FRAMES, NENV, drive

MODE = np.array(["hold", "default", "invalid", "hold"])


def test_observation_validity_tool():
    sim = scene()
    reference = ops.reference("observation_validity")
    widths = sim._model.sensor_dim
    channels = len(widths)
    step = np.float32(sim._model.opt.timestep)
    max_age = np.array([1, 0, 2, 0], np.float32) * step
    default = np.linspace(-1, 1, int(widths.sum()), dtype=np.float32)
    rows = np.arange(NENV)[:, None]
    actual = expected = None
    for frame in range(FRAMES):
        sim.write(**drive(frame))
        sim.step()
        state = sim.read("sensordata", "time")
        lag = ((rows + np.arange(channels) + frame) % 3).astype(np.float32) * step
        timestamp = state["time"][:, None] - lag
        valid = (rows + np.arange(channels) + frame) % 4 != 0
        actual = sim.tool("observation_validity", timestamp=timestamp, valid=valid, max_age=max_age, mode=MODE,
                          default=default, history=None if actual is None else actual.history)
        expected = reference(state["sensordata"], timestamp, valid, state["time"], widths, max_age, MODE, default,
                             None if expected is None else expected.history)
        same(actual, expected)
    assert expected.valid.any() and not expected.valid.all()
