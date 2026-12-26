"""view_joint_margins as a query: limit margins of the hinge and slide joints of a stepped pendula batch."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.types import JointType
from tests.sensors.wiring.test_actuator_work_view import matches, stepped

HORIZON = 0.1


def test_view_joint_margins_query():
    sim = stepped()
    model = sim._model.cast(np.float64)
    state = sim.read('qpos', 'qvel')
    nenv = len(state['qpos'])
    data = SimpleNamespace(nenv=nenv, dtype=state['qpos'].dtype, **state)
    result = sim.query('view_joint_margins', horizon=HORIZON)
    expected = ops.reference('view_joint_margins')(model, data, np.full(nenv, HORIZON))
    matches(result, expected)
    assert result.valid.any()


@pytest.mark.parametrize('device', ('reference', pytest.param('simulator', marks=pytest.mark.simulator)))
def test_view_joint_margins_blanks_a_blown_up_environment(device):
    """A NaN qvel of one environment blanks that environment's entries of the joint (valid False, NaN
    margins, no violation); every other entry matches the finite query and nothing raises."""
    from neuron_sim.sensors.wiring import view_joint_margins as wiring

    sim = stepped(dtype=np.float32)
    model = sim._model.cast(np.float32)
    state = sim.read('qpos', 'qvel')
    joints = np.flatnonzero((model.jnt_type == JointType.HINGE) | (model.jnt_type == JointType.SLIDE))
    clean = wiring.run(sim, state['qpos'], state['qvel'], device, HORIZON)
    qvel = state['qvel'].copy()
    qvel[1, model.jnt_dofadr[joints[0]]] = np.nan
    blown = wiring.run(sim, state['qpos'], qvel, device, HORIZON)
    assert not blown.valid[1, 0].any() and not blown.predicted_violation[1, 0].any()
    assert np.isnan(blown.margin[1, 0]).all() and np.isnan(blown.approach_speed[1, 0]).all()
    assert np.isnan(blown.predicted_qpos[1, 0])
    keep = np.ones(blown.predicted_qpos.shape, bool)
    keep[1, 0] = False
    for got, want in zip(blown, clean, strict=True):
        assert_array_equal(np.asarray(got)[keep], np.asarray(want)[keep])
