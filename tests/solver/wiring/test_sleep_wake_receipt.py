"""sleep_wake_receipt as a tool: external wake requests staged into the sleep advance and acknowledged."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.solver.sleep.sleep_wake_receipt import WakeEvent, prepare_wake
from tests.solver.wiring.test_sleep_restart import sleep_sim


def test_sleep_wake_receipt_stage_and_finish():
    sim = sleep_sim()
    solver = sim.solver('solver')
    sim.step(5)
    assert solver.read('sleeping')['sleeping'].all()
    event = WakeEvent(0, 1, 5, 7)
    step = np.array([5])
    state = solver.read('sleeping', 'fixed', 'reset', 'flags')
    expected = prepare_wake(SimpleNamespace(nenv=1, **state), np.arange(1), np.array([[0, 1]]), step, (event,))
    batch = sim.tool('sleep_wake_receipt', step=step, events=(event,))
    assert_array_equal(batch.wake_request, expected.wake_request)
    assert batch.wake_request[0, 1] and not batch.wake_request[0, 0]
    assert_array_equal(solver.read('wake_request')['wake_request'], batch.wake_request)
    sim.step()
    outputs = solver.read('flags', 'reset', 'wake_request', 'wake', 'active')
    receipt = sim.tool('sleep_wake_receipt', staged=batch)
    assert receipt == batch.finish(SimpleNamespace(**outputs), completed=np.ones(1, np.bool_))


def test_sleep_wake_receipt_needs_a_step():
    sim = sleep_sim()
    with pytest.raises(ValueError, match='step'):
        sim.tool('sleep_wake_receipt')
