"""drive_tracking_view as a query: command tracking against the drives' lengths of a stepped pendula batch."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import stepped

BAND, HOLD = 0.1, 0.02
NUMERIC = ('time', 'actual', 'duration', 'absolute_error', 'squared_error', 'overshoot')


def samples(sim):
    """One sample per actuator at the current time: the stream the query builds."""
    DriveEvents = ops.reference('drive_tracking_view', 'DriveEvents')
    state = sim.read('time', 'actuator_length')
    nenv, nu = state['actuator_length'].shape
    return DriveEvents(np.tile(np.arange(nu, dtype=np.int32), (nenv, 1)),
                       np.repeat(state['time'][:, None], nu, axis=1), state['actuator_length'])


def test_drive_tracking_view_query():
    sim = stepped()
    DriveEvents = ops.reference('drive_tracking_view', 'DriveEvents')
    reference = ops.reference('drive_tracking_view')
    first = samples(sim)
    commands = DriveEvents(first.drive_id, first.time.copy(), first.value + 0.05)
    result = sim.query('drive_tracking_view', band=BAND, hold=HOLD, commands=commands)
    expected = reference(commands, first, first.value.shape[1], band=BAND, hold=HOLD)
    for name in NUMERIC:
        assert_array_equal(getattr(result.state, name), getattr(expected.state, name), err_msg=name)
    sim.step()
    sim.forward()
    second = samples(sim)
    later = sim.query('drive_tracking_view', band=BAND, hold=HOLD, state=result.state)
    expected = reference(DriveEvents(*(np.zeros((len(second.time), 0), field.dtype) for field in second)), second,
                         second.value.shape[1], band=BAND, hold=HOLD, state=expected.state)
    for name in NUMERIC:
        assert_array_equal(getattr(later.state, name), getattr(expected.state, name), err_msg=name)
    assert np.all(later.state.duration > 0)


@pytest.mark.simulator
def test_drive_tracking_view_query_on_simulator():
    """The operator has no device entry: on a simulator Sim the query runs the cpu reference on its frame."""
    sim = stepped(nenv=2, steps=0, device='sim', dtype=np.float32)
    sim.forward()
    DriveEvents = ops.reference('drive_tracking_view', 'DriveEvents')
    first = samples(sim)
    commands = DriveEvents(first.drive_id, first.time.copy(), first.value + np.float32(0.05))
    result = sim.query('drive_tracking_view', band=BAND, hold=HOLD, commands=commands)
    expected = ops.reference('drive_tracking_view')(commands, first, first.value.shape[1], band=BAND, hold=HOLD)
    for name in NUMERIC:
        assert_array_equal(getattr(result.state, name), getattr(expected.state, name), err_msg=name)
    assert result.state.time.dtype == np.float32
