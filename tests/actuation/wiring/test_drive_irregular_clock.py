import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.drives.drive_irregular_clock.reference import IrregularClockState
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry


def test_drive_irregular_clock_holds_events_in_step():
    omega, damping = np.array([30, 20, 50], np.float32), np.array([.5, 1, 2], np.float32)
    event_time = np.array([[.004, .02, 0, 0], [.0, .006, .008, 0], [.03, 0, 0, 0]], np.float32)
    rng = np.random.default_rng(5)
    event_ctrl = rng.uniform(-1, 1, (NENV, 4, 3)).astype(np.float32)
    event_count = np.array([[2], [3], [1]], np.int32)
    before = entry()
    sim = case(actuation.Options(drive=ops.Use('drive_irregular_clock', capacity=4, omega=omega, damping=damping)))
    solver = sim.solver('actuation')
    solver.write(drive_irregular_clock_event_time=event_time, drive_irregular_clock_event_ctrl=event_ctrl,
                 drive_irregular_clock_event_count=event_count)
    sim.step()
    zeros = np.zeros((NENV, 3), np.float32)
    expected = ops.reference('drive_irregular_clock')(
        IrregularClockState(np.zeros(NENV, np.float32), zeros, before['act'], zeros, event_time, event_ctrl,
                            event_count[:, 0]), TIMESTEP, omega=omega, damping=damping)
    state = solver.read()
    assert_array_equal(sim.read('act')['act'], expected.act)
    assert_array_equal(state['drive_irregular_clock_command'], expected.ctrl)
    assert_array_equal(state['drive_irregular_clock_act_dot'], expected.act_dot)
    assert_array_equal(state['drive_irregular_clock_pending'][:, 0], expected.count)
    plain = case()
    plain.write(act=expected.act, ctrl=expected.ctrl)
    plain.forward()
    loads = plain.read('actuator_force', 'qfrc_actuator')
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], loads['actuator_force'])
    assert_array_equal(after['qfrc_actuator'], loads['qfrc_actuator'])


def test_drive_irregular_clock_printed_example_attaches():
    """The call the catalogue prints (CONSTANTS, then EXAMPLE) is one that attaches and steps."""
    from neuron_sim.actuation.wiring import drive_irregular_clock as glue

    values = dict(capacity=4, tau=np.array([.05, .1, .2], np.float32))
    sim = case(actuation.Options(drive=ops.Use('drive_irregular_clock',
                                               **{name: values[name] for name in (*glue.CONSTANTS, *glue.EXAMPLE)})))
    sim.step()
