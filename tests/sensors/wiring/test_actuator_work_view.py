"""actuator_work_view as a query: actuator power and work ledgers of a stepped pendula batch."""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.support import fixtures

FORCES = ('ctrl', 'qfrc_applied', 'xfrc_applied')


def stepped(nenv=3, steps=2, device='reference', dtype=np.float64):
    """The pendula scene (free, ball, slide and hinge joints, springs, dampers, actuators, tendons) from
    seeded states with controls and applied loads, stepped and recomputed into one consistent frame."""
    model = fixtures.model('pendula')
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    sources = fixtures.states(model, nenv, seed=31)
    sim = Sim(model, nenv, device, dtype)
    sim.reset(**{name: np.array([getattr(row, name) for row in sources], dtype) for name in ('qpos', 'qvel')})
    sim.write(**{name: np.array([getattr(row, name) for row in sources], dtype) for name in FORCES})
    if steps:
        sim.step(steps)
        sim.forward()
    return sim


def matches(actual, expected):
    """Two results are equal field by field, nested tuples included."""
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for got, want in zip(actual, expected, strict=True):
            matches(got, want)
    else:
        assert_array_equal(actual, expected)


def test_actuator_work_view_query():
    sim = stepped()
    model = sim._model
    nu = model.nu
    ids = np.arange(nu) % 2
    reference = ops.reference('actuator_work_view')
    old = None
    for _ in range(2):
        state = sim.read('actuator_moment', 'qvel', 'actuator_force')
        result = sim.query('actuator_work_view', group_ids=ids, old_work=old)
        expected = reference(state['actuator_moment'], state['qvel'], state['actuator_force'], ids, 2,
                             model.opt.timestep, old)
        matches(result, expected)
        assert np.any(result.actuator_power.net != 0)
        old = result.next_work
        sim.step()
        sim.forward()


@pytest.mark.simulator
def test_actuator_work_view_query_on_simulator():
    """The operator has no device entry: on a simulator Sim the query runs the cpu reference on its frame."""
    sim = stepped(nenv=2, steps=0, device='sim', dtype=np.float32)
    sim.forward()
    model = sim._model
    ids = np.arange(model.nu) % 2
    state = sim.read('actuator_moment', 'qvel', 'actuator_force')
    result = sim.query('actuator_work_view', group_ids=ids)
    expected = ops.reference('actuator_work_view')(state['actuator_moment'], state['qvel'], state['actuator_force'],
                                                   ids, 2, model.opt.timestep, None)
    matches(result, expected)
    assert result.actuator_power.net.dtype == np.float32
