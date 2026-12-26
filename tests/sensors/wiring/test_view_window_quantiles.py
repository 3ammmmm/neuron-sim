"""Duration-weighted quantiles of sensor rings over the window that ends at the current time, through sim.query."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_history import recorded, same
from tests.support.cases.sensors_sequence import NENV

LEVELS = np.array([0, 0.25, 0.5, 1], np.float32)


def test_view_window_quantiles_query():
    sim, values, times = recorded()
    timestamps = times.ring[..., 0]
    episode = np.zeros(timestamps.shape, np.int64)
    current = np.zeros(NENV, np.int64)
    window = np.float32(2.5 * sim._model.opt.timestep)
    time = sim.read("time")["time"]

    actual = sim.query("view_window_quantiles", ring=values.ring, cursor=values.cursor, length=values.length,
                       timestamps=timestamps, episode=episode, current_episode=current, window=window, levels=LEVELS)
    expected = ops.reference("view_window_quantiles")(values.ring, values.cursor, values.length, timestamps, episode,
                                                      current, time, np.full(NENV, window), LEVELS)
    same(actual, expected)
    assert expected.valid.any()
