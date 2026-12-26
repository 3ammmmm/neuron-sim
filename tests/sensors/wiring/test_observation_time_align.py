"""Sensor rings kept by the observation history tool, sampled through sim.query at and before the current time."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_history import recorded, same
from tests.support.cases.sensors_sequence import NENV


def test_observation_time_align_query():
    sim, values, times = recorded()
    width = values.ring.shape[2]
    kinds = ("discrete",) + ("continuous",) * (width - 1)
    episode = np.zeros(times.ring.shape[:2], np.int64)
    current = np.zeros(NENV, np.int64)
    timestamps = times.ring[..., 0]
    rings = (values.ring, values.cursor, values.length, timestamps, episode, current)
    reference = ops.reference("observation_time_align")
    time = sim.read("time")["time"]

    actual = sim.query("observation_time_align", ring=values.ring, cursor=values.cursor, length=values.length,
                       timestamps=timestamps, episode=episode, current_episode=current, kinds=kinds)
    same(actual, reference(*rings, time[:, None], kinds))

    query = time[:, None] - np.array([0.5, 1.5, 9], np.float32) * np.float32(sim._model.opt.timestep)
    actual = sim.query("observation_time_align", ring=values.ring, cursor=values.cursor, length=values.length,
                       timestamps=timestamps, episode=episode, current_episode=current, kinds=kinds, query=query)
    expected = reference(*rings, query, kinds)
    same(actual, expected)
    assert expected.valid[:, :2].all() and not expected.valid[:, 2].any()
