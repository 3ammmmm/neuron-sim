"""group_observation_stats as a query: per-group running statistics of the sensordata frame."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.sensors.wiring.test_observation_stats import SCENE, frame, same, stepped


def test_group_observation_stats_merges_the_sensor_frame_per_group():
    sim = stepped(nenv=4)
    groups = np.array([0, 1, 0, 1])
    reference = ops.reference('group_observation_stats')
    first = sim.query('group_observation_stats', group_ids=groups)
    shape = (2, frame(sim).shape[1])
    zero = np.zeros(shape, np.float32)
    same(first, reference(frame(sim), groups, np.zeros(shape, np.int64), zero, zero))
    sim.step()
    reset = np.array([1])
    second = sim.query('group_observation_stats', group_ids=groups, count=first.count, mean=first.mean,
                       m2=first.m2, reset_ids=reset)
    same(second, reference(frame(sim), groups, first.count, first.mean, first.m2, reset_ids=reset))
    assert (second.count[0] == 4).all() and (second.count[1] == 2).all()


def test_group_observation_stats_declared_group_count():
    sim = stepped(nenv=2)
    groups = np.array([0, 0])
    result = sim.query('group_observation_stats', group_ids=groups, ngroup=3)
    assert result.count.shape == (3, frame(sim).shape[1])
    assert (result.count[1:] == 0).all()


@pytest.mark.simulator
def test_group_observation_stats_query_on_simulator():
    """The operator has no device entry: on a simulator Sim the query runs the cpu reference on its frame."""
    sim = Sim(SCENE, 2, 'sim')
    sim.forward()
    groups = np.array([0, 1])
    obs = frame(sim)
    result = sim.query('group_observation_stats', group_ids=groups)
    zero = np.zeros((2, obs.shape[1]), obs.dtype)
    same(result, ops.reference('group_observation_stats')(obs, groups, np.zeros(zero.shape, np.int64), zero, zero))
    assert result.mean.dtype == obs.dtype
