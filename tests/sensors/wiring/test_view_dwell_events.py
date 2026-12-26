"""view_dwell_events as a query: dwell events of the swing angle reading, one call per step."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_stats import SWING, TIMESTEP, frame, same, stepped


def test_view_dwell_events_advances_by_the_timestep():
    sim = stepped(steps=0)
    channels = np.array([SWING])
    reference = ops.reference('view_dwell_events')
    zeros = np.zeros(3, np.int64)
    state = expected = None
    for _ in range(5):
        sim.step()
        result = sim.query('view_dwell_events', channels=channels, enter=0.1, exit=-0.1, dwell=2 * TIMESTEP,
                           state=state)
        expected = reference(frame(sim)[:, channels], 0.1, -0.1, 2 * TIMESTEP, TIMESTEP, generation=zeros,
                             state=None if expected is None else expected.state)
        same(result, expected)
        state = result.state


def test_view_dwell_events_generation_clears_rows():
    sim = stepped()
    first = sim.query('view_dwell_events', channels=np.array([SWING]), enter=0.1, exit=-0.1, dwell=0.0)
    sim.step()
    generation = np.array([0, 1, 0])
    second = sim.query('view_dwell_events', channels=np.array([SWING]), enter=0.1, exit=-0.1, dwell=0.0,
                       generation=generation, dt=0.5, state=first.state)
    same(second, ops.reference('view_dwell_events')(frame(sim)[:, [SWING]], 0.1, -0.1, 0.0, 0.5,
                                                    generation=generation, state=first.state))
