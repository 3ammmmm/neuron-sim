"""Caller-filled observation packets delivered through sim.tool on the simulation's frame clock."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_history import same, scene
from tests.support.cases.sensors_sequence import FRAMES, NENV, drive

GROUPS, PACKETS, CHANNELS = 2, 3, 2


def test_observation_packet_view_tool():
    sim = scene()
    reference = ops.reference("observation_packet_view")
    shape = (NENV, GROUPS, PACKETS)
    values = np.arange(np.prod(shape) * CHANNELS, dtype=np.float32).reshape(*shape, CHANNELS)
    present = np.ones(values.shape, bool)
    present[0, 1, 0, 1] = False
    generation = np.zeros(shape, np.int64)
    sequence = np.broadcast_to(np.arange(PACKETS), shape).copy()
    sample_time = np.broadcast_to(np.arange(PACKETS), shape).copy()
    arrival = sample_time + np.arange(NENV)[:, None, None] % 3
    table = dict(values=values, present=present, generation=generation, sequence=sequence, sample_time=sample_time,
                 arrival=arrival, timeout=np.int64(2))
    actual = expected = None
    for frame in range(FRAMES):
        sim.write(**drive(frame))
        sim.step()
        time = sim.read("time")["time"]
        now = np.rint(time.astype(np.float64) / sim._model.opt.timestep).astype(np.int64)
        actual = sim.tool("observation_packet_view", state=actual, **table)
        expected = reference(values, present, generation, sequence, sample_time, arrival, now, table["timeout"],
                             expected)
        same(actual, expected)
    assert expected.accepted.any()
