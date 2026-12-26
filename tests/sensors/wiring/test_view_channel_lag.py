"""view_channel_lag as a query: lag correlation of two sensordata columns of the observation_history ring that
``sim.tool`` fills while stepping."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_observation_stats import SWING, SWING_VEL, frame, same, stepped


def recorded(steps, capacity):
    """The arm after ``steps`` steps, every frame's sensordata appended to a ring of ``capacity`` frames."""
    sim = stepped(steps=0)
    history = frames = None
    for _ in range(steps):
        sim.step()
        if history is None:
            history = sim.tool('observation_history', capacity=capacity)
        else:
            history = sim.tool('observation_history', ring=history.ring, cursor=history.cursor, length=history.length)
        frames = frame(sim)[:, None] if frames is None else np.concatenate((frames, frame(sim)[:, None]), axis=1)
    return sim, history, frames


@pytest.mark.parametrize('steps', [12, 16], ids=['partial', 'wrapped'])
def test_view_channel_lag_on_the_recorded_ring(steps):
    """The query equals the operator on the ring's frames oldest first; unfilled slots are missing samples."""
    capacity = 14
    sim, history, frames = recorded(steps, capacity)
    result = sim.query('view_channel_lag', ring=history.ring, cursor=history.cursor, length=history.length,
                       first=SWING, second=SWING_VEL, min_lag=-3, max_lag=3, min_overlap=4)
    kept = frames[:, -capacity:]
    missing = capacity - kept.shape[1]
    first, second = (np.ascontiguousarray(np.pad(kept[..., column], ((0, 0), (missing, 0)))) for column in
                     (SWING, SWING_VEL))
    present = np.ascontiguousarray(np.broadcast_to(np.arange(capacity) >= missing, first.shape))
    same(result, ops.reference('view_channel_lag')(first, second, -3, 3, first_valid=present, second_valid=present,
                                                   min_overlap=4))
    assert result.lags.tolist() == list(range(-3, 4))
    assert result.best_valid.all()
    assert (result.overlap[:, 3] == min(steps, capacity)).all()


def test_view_channel_lag_refuses_other_rings():
    sim, history, _ = recorded(4, 6)
    with pytest.raises(ValueError, match='sensordata frames'):
        sim.query('view_channel_lag', ring=history.ring[..., :3], cursor=history.cursor, length=history.length,
                  first=0, second=1, min_lag=0, max_lag=1)
    with pytest.raises(ValueError, match='sensordata columns'):
        sim.query('view_channel_lag', ring=history.ring, cursor=history.cursor, length=history.length,
                  first=SWING, second=history.ring.shape[2], min_lag=0, max_lag=1)
