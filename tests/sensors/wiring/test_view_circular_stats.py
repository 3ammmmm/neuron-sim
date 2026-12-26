"""view_circular_stats as a query: circular statistics of the joint angle readings, continued over steps."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_stats import SPIN, SWING, frame, same, stepped


def test_view_circular_stats_continues_the_unwrapped_history():
    sim = stepped()
    channels = np.array([SWING, SPIN])
    groups = np.array([0, 1])
    periods = np.full(2, 2 * np.pi, np.float32)
    reference = ops.reference('view_circular_stats')
    first = sim.query('view_circular_stats', channels=channels, group_ids=groups, periods=periods)
    same(first, reference(frame(sim)[:, channels], groups, periods))
    sim.step()
    second = sim.query('view_circular_stats', channels=channels, group_ids=groups, periods=periods,
                       unwrapped=first.unwrapped, history_valid=first.history_valid)
    same(second, reference(frame(sim)[:, channels], groups, periods, unwrapped=first.unwrapped,
                           history_valid=first.history_valid))
    assert second.valid.all() and second.history_valid.all()
