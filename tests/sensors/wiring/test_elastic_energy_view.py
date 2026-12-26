"""elastic_energy_view as a query: spring energy and damper losses of a stepped pendula batch."""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches, stepped

FIELDS = ('qpos', 'qvel', 'ten_length', 'ten_velocity')


def test_elastic_energy_view_query():
    sim = stepped()
    model = sim._model.cast(np.float64)
    reference = ops.reference('elastic_energy_view')
    history = None
    for _ in range(2):
        state = sim.read(*FIELDS)
        data = SimpleNamespace(nenv=len(state['qpos']), dtype=state['qpos'].dtype, **state)
        result = sim.query('elastic_energy_view', history=history)
        expected = reference(model, data, model.opt.timestep, history=history)
        matches(result, expected)
        assert np.any(result.energy != 0) and np.any(result.dissipation_rate != 0)
        history = result.dissipated
        sim.step()
        sim.forward()
