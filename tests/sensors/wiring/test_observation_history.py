"""Observation rings kept by the caller through sim.tool: each frame of the simulation is appended and read back."""

import numpy as np
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.support.cases.sensors_sequence import FRAMES, NENV, XML, drive, inputs

AGES = np.array([0, 1, 4])


def same(actual, expected):
    """Every field of two results equal, through named tuples and mappings."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            same(actual[key], value)
    elif isinstance(expected, tuple):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for item, value in zip(actual, expected, strict=True):
            same(item, value)
    else:
        equal(actual, expected, strict=True)


def scene():
    """The sensor sequence case on the reference device, before its first frame."""
    sim = Sim(XML, NENV, "reference")
    sim.write(**inputs())
    return sim


def recorded(capacity=3):
    """The scene after every frame of the case, with its sensor readings and times kept in rings by the tool."""
    sim = scene()
    values = sim.tool("observation_history", capacity=capacity)
    times = sim.tool("observation_history", fields=("time",), capacity=capacity)
    for frame in range(FRAMES):
        sim.write(**drive(frame))
        sim.step()
        values = sim.tool("observation_history", ring=values.ring, cursor=values.cursor, length=values.length)
        times = sim.tool("observation_history", ring=times.ring, cursor=times.cursor, length=times.length,
                         fields=("time",))
    return sim, values, times


def test_observation_history_tool():
    sim = scene()
    reference = ops.reference("observation_history")
    capacity = 3
    actual = expected = None
    for frame in range(FRAMES):
        sim.write(**drive(frame))
        sim.step()
        obs = sim.read("sensordata")["sensordata"]
        if actual is None:
            actual = sim.tool("observation_history", capacity=capacity, ages=AGES)
            start = (np.zeros((NENV, capacity, obs.shape[1]), obs.dtype), np.zeros(NENV, np.int64),
                     np.zeros(NENV, np.int64))
        else:
            actual = sim.tool("observation_history", ring=actual.ring, cursor=actual.cursor, length=actual.length,
                              ages=AGES)
            start = expected[:3]
        expected = reference(obs, *start, AGES)
        same(actual, expected)
    assert np.any(expected.view[:, 0] != 0)


def test_observation_history_time_ring():
    sim, values, times = recorded()
    time = sim.read("time")["time"]
    equal(times.view[:, 0, 0], time, strict=True)
    equal(times.cursor, values.cursor, strict=True)
    equal(times.length, values.length, strict=True)
