"""Per-channel sensor rings read through sim.query at the current simulation time."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_history import recorded, same
from tests.support.cases.sensors_sequence import NENV


def test_observation_time_view_query():
    sim, values, times = recorded()
    ring = values.ring
    capacity, channels = ring.shape[1:]
    stamps = np.broadcast_to(times.ring, ring.shape).copy()
    live = np.broadcast_to((np.arange(capacity) < values.length[:, None])[..., None], ring.shape).copy()
    sample_id = np.where(live, np.arange(capacity)[None, :, None], -1).astype(np.int64)
    episode_id = np.zeros(ring.shape, np.int64)
    cursor = np.broadcast_to(values.cursor[:, None], (NENV, channels)).copy()
    current = np.zeros(NENV, np.int64)
    linear = np.arange(channels) % 2 == 0
    arguments = dict(ring=ring, time=stamps, sample_id=sample_id, episode_id=episode_id, valid=live, cursor=cursor,
                     current_episode=current, linear=linear)
    reference = ops.reference("observation_time_view")
    time = sim.read("time")["time"]

    actual = sim.query("observation_time_view", **arguments)
    expected = reference(**arguments, query_time=time)
    same(actual, expected)
    assert expected.valid.all()

    earlier = time - np.float32(0.5 * sim._model.opt.timestep)
    same(sim.query("observation_time_view", **arguments, query_time=earlier, max_age=0),
         reference(**arguments, query_time=earlier, max_age=0))
