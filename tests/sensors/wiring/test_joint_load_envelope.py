"""joint_load_envelope as a query: actuator loads of a stepped pendula batch against two-sided ratings."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches, stepped


def test_joint_load_envelope_query():
    sim = stepped()
    model = sim._model
    positive, negative = np.full(model.nv, 0.5), np.full(model.nv, 0.25)
    reference = ops.reference('joint_load_envelope')
    state = expected = None
    for frame in range(3):
        load = sim.read('qfrc_actuator')['qfrc_actuator']
        reset_ids = [0] if frame == 2 else []
        state = sim.query('joint_load_envelope', positive=positive, negative=negative, reset_ids=reset_ids,
                          state=state)
        expected = reference(load, positive, negative, model.jnt_dofadr, model.opt.timestep,
                             reset_ids=np.asarray(reset_ids, np.intp), state=expected)
        matches(state, expected)
        sim.step()
        sim.forward()
    assert np.any(state.dof.utilization != 0)


@pytest.mark.simulator
def test_joint_load_envelope_query_on_simulator():
    """The operator has no device entry: on a simulator Sim the query runs the cpu reference on its frame."""
    sim = stepped(nenv=2, steps=0, device='sim', dtype=np.float32)
    sim.forward()
    model = sim._model
    positive, negative = np.full(model.nv, 0.5, np.float32), np.full(model.nv, 0.25, np.float32)
    load = sim.read('qfrc_actuator')['qfrc_actuator']
    result = sim.query('joint_load_envelope', positive=positive, negative=negative)
    expected = ops.reference('joint_load_envelope')(load, positive, negative, model.jnt_dofadr, model.opt.timestep,
                                                    reset_ids=np.zeros(0, np.intp))
    matches(result, expected)
    assert result.time.dtype == np.float32


def test_joint_load_envelope_query_skips_a_nan_load_in_its_own_row():
    """A NaN load in one environment counts as an invalid axis there (zero use, streak broken); the other
    environments match the operator and nothing raises. An explicit valid over a NaN load still raises."""
    sim = stepped()
    model = sim._model
    positive, negative = np.full(model.nv, 0.5), np.full(model.nv, 0.25)
    load = sim.read('qfrc_actuator')['qfrc_actuator'].copy()
    load[1, 0] = np.nan
    result = sim.query('joint_load_envelope', positive=positive, negative=negative, load=load)
    expected = ops.reference('joint_load_envelope')(load, positive, negative, model.jnt_dofadr, model.opt.timestep,
                                                    valid=np.isfinite(load), reset_ids=np.zeros(0, np.intp))
    matches(result, expected)
    assert result.dof.utilization[1, 0] == 0 and result.dof.duration[1, 0] == 0
    with pytest.raises(ValueError, match='finite'):
        sim.query('joint_load_envelope', positive=positive, negative=negative, load=load, valid=True)
