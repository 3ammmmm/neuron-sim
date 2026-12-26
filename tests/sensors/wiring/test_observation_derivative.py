"""Velocity of the sliding body estimated through sim.query from its poses at successive frames."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_history import same, scene
from tests.support.cases.sensors_sequence import FRAMES, NENV, drive

BODY = 1


def test_observation_derivative_query():
    sim = scene()
    reference = ops.reference("observation_derivative")
    episode = np.zeros(NENV, np.int64)
    actual = expected = None
    for frame in range(FRAMES):
        sim.write(**drive(frame))
        sim.step()
        state = sim.read("xpos", "xquat", "time")
        sample = np.full(NENV, frame, np.int64)
        actual = sim.query("observation_derivative", body=BODY, sample_id=sample, episode_id=episode,
                           state=None if actual is None else actual.state)
        expected = reference(state["xpos"][:, BODY], state["xquat"][:, BODY], state["time"], sample, episode,
                             None if expected is None else expected.state)
        same(actual, expected)
    assert (expected.order == 2).all() and np.any(expected.linvel != 0)
