"""Time integral, mean and RMS of sensor rings over the window that ends at the current time, through sim.query."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_history import recorded, same


def test_observation_window_query():
    sim, values, times = recorded()
    timestamps = times.ring[..., 0]
    rings = (values.ring, values.cursor, values.length, timestamps)
    reference = ops.reference("observation_window")
    time = sim.read("time")["time"]
    duration = np.float32(2 * sim._model.opt.timestep)

    actual = sim.query("observation_window", ring=values.ring, cursor=values.cursor, length=values.length,
                       timestamps=timestamps, duration=duration)
    expected = reference(*rings, time - duration, time)
    same(actual, expected)
    assert expected.valid.all()

    start = time - 3 * duration
    end = time - duration
    same(sim.query("observation_window", ring=values.ring, cursor=values.cursor, length=values.length,
                   timestamps=timestamps, start=start, end=end), reference(*rings, start, end))
