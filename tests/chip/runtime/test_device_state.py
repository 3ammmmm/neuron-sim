"""Declared extension state written into the resident batch, and state the step carries without a kernel."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.runtime import attach, step_extension
from neuron_sim.sim import Sim
from tests.runtime.test_device_state import MODEL, carried, history

pytestmark = pytest.mark.chip

NENV = 2


def test_carried_state_is_kept_written_and_reset():
    sim = Sim(ns.asset(MODEL), NENV, 'trn')
    start = history()
    step_extension.enable(sim, carried(), test_history=start)
    sim.step()
    assert_array_equal(step_extension.read_state(sim)['test_history'], start)
    attach.write_state(sim, test_history=start + 1)
    sim.step()
    assert_array_equal(step_extension.read_state(sim)['test_history'], start + 1)
    sim.reset([1])
    expected = start + 1
    expected[1] = start[1]
    assert_array_equal(step_extension.read_state(sim)['test_history'], expected)


def test_write_state_checks_the_logical_shape():
    sim = Sim(ns.asset(MODEL), NENV, 'trn')
    step_extension.enable(sim, carried(), test_history=history())
    with pytest.raises(ValueError, match='test_history'):
        attach.write_state(sim, test_history=np.zeros((NENV, 4), np.float32))
