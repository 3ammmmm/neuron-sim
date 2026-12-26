"""view_channel_covariance as a query: running covariance of sensordata channel groups over steps."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_stats import ACCELEROMETER, GYRO, frame, same, stepped


def test_view_channel_covariance_accumulates_one_sample_per_call():
    """Three calls equal three operator calls on (E, 1, G, C) frames of the selected columns."""
    sim = stepped()
    channels = np.stack((np.r_[GYRO], np.r_[ACCELEROMETER]))
    reference = ops.reference('view_channel_covariance')
    state = expected = None
    for _ in range(3):
        sim.step()
        state = sim.query('view_channel_covariance', channels=channels, state=state)
        expected = reference(frame(sim)[:, channels][:, None], expected)
        same(state, expected)
    assert state.count.shape == (3, 2) and (state.count == 3).all()
    assert state.m2.shape == (3, 2, 3, 3)


def test_view_channel_covariance_sample_mask_and_reset():
    sim = stepped()
    channels = np.r_[GYRO]
    first = sim.query('view_channel_covariance', channels=channels)
    sim.step()
    mask = np.array([[True], [False], [True]])
    second = sim.query('view_channel_covariance', channels=channels, state=first, mask=mask, reset_ids=np.array([2]))
    expected = ops.reference('view_channel_covariance')(frame(sim)[:, channels[None]][:, None], first,
                                                        mask=mask[:, None], reset_ids=np.array([2]))
    same(second, expected)
    assert second.count[:, 0].tolist() == [2, 1, 1]
