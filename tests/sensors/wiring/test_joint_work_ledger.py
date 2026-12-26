"""joint_work_ledger as a query: per-joint power by source and episode work of a stepped pendula batch."""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches, stepped

FIELDS = ('qvel', 'qfrc_actuator', 'qfrc_passive', 'qfrc_applied', 'xfrc_applied', 'xipos', 'subtree_com', 'cdof')


def test_joint_work_ledger_query():
    sim = stepped()
    model = sim._model.cast(np.float64)
    reference = ops.reference('joint_work_ledger')
    work = expected = None
    for frame in range(3):
        state = sim.read(*FIELDS)
        data = SimpleNamespace(nenv=len(state['qvel']), dtype=state['qvel'].dtype, **state)
        done = np.arange(data.nenv) == 0 if frame == 2 else None
        result = sim.query('joint_work_ledger', state=work, done=done)
        expected = reference(model, data, model.opt.timestep, state=expected, done=done)
        matches(result, expected)
        work, expected = result.state, expected.state
        sim.step()
        sim.forward()
    assert np.any(result.power[..., 2] != 0) and result.final_valid[0]
