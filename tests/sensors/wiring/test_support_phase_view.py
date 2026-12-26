"""support_phase_view as a query: foot support phases of a standing quadruped batch, frame by frame."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches
from tests.sensors.wiring.test_contact_report import standing
from tests.sensors.wiring.test_view_support_wrench import foot_groups

HIGH, LOW, DWELL = 1.0, 0.5, 0.004


def test_support_phase_view_query():
    mjm, sim = standing(steps=20)
    groups = foot_groups(mjm)
    reference = ops.reference('support_phase_view')
    state = expected = None
    for _ in range(4):
        load = sim.query('view_support_wrench', geom_group=groups).normal_load
        time = sim.read('time')['time']
        result = sim.query('support_phase_view', geom_group=groups, high=HIGH, low=LOW, min_duration=DWELL,
                           state=state)
        expected = reference(load, time, HIGH, LOW, DWELL, state=expected)
        matches(result, expected)
        given = sim.query('support_phase_view', normal_load=load, high=HIGH, low=LOW, min_duration=DWELL,
                          state=state)
        matches(given, expected)
        state = result
        sim.step(5)
        sim.forward()
    assert np.all(state.initialized)


@pytest.mark.simulator
def test_support_phase_view_query_on_simulator():
    """The operator has no device entry: on a simulator Sim the phase update runs the cpu reference."""
    _, sim = standing(device='sim', nenv=2, steps=0, dtype=np.float32)
    load = np.array([[2.0, 0.0, 2.0, 0.0], [0.0, 2.0, 0.0, 2.0]], np.float32)
    time = sim.read('time')['time']
    result = sim.query('support_phase_view', normal_load=load, high=HIGH, low=LOW, min_duration=DWELL)
    expected = ops.reference('support_phase_view')(load, time, HIGH, LOW, DWELL)
    matches(result, expected)
    assert result.last_time.dtype == np.float32
