"""scalar_observation_fusion as a query: two rate readings of the swing joint fused, one call per step."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_stats import GYRO, SWING_VEL, TIMESTEP, frame, same, stepped


def test_scalar_observation_fusion_carries_the_filter_state():
    """The gyro axis along the swing hinge and the joint velocity reading are two sources of one channel."""
    sim = stepped()
    channels = np.array([[GYRO.start + 1, SWING_VEL]])
    noise = np.array([0.01, 0.02], np.float32)
    reference = ops.reference('scalar_observation_fusion')
    state = expected = None
    for _ in range(3):
        sim.step()
        result = sim.query('scalar_observation_fusion', channels=channels, process_variance=0.1, bias=0.0,
                           measurement_variance=noise, state=state)
        expected = reference(frame(sim)[:, channels], TIMESTEP, 0.1, 0.0, noise,
                             state=None if expected is None else expected.state)
        same(result, expected)
        state = result.state
    assert result.state.initialized.all() and (result.count == 2).all()


def test_scalar_observation_fusion_one_source_per_channel():
    sim = stepped()
    channels = np.array([SWING_VEL])
    result = sim.query('scalar_observation_fusion', channels=channels, process_variance=0.1, bias=0.0,
                       measurement_variance=0.01, dt=0.0)
    same(result, ops.reference('scalar_observation_fusion')(frame(sim)[:, channels[:, None]], 0.0, 0.1, 0.0, 0.01))
