import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.drives.drive_fractional_delay.reference import History
from tests.actuation.wiring.test_drive_lag import NENV, RANGES, TIMESTEP, case, entry, projected


def test_drive_fractional_delay_replaces_actuation():
    constants = dict(delay=np.float32(.005), second_order=np.array([True, False, True]),
                     gain=np.array([4, 2, 3], np.float32), bias=np.array([0, 0, .5], np.float32),
                     tau_rise=np.full(3, .05, np.float32), tau_release=np.full(3, .2, np.float32),
                     omega=np.array([30, 20, 50], np.float32), damping=np.array([.5, 1, 2], np.float32))
    before = entry()
    sim = case(actuation.Options(drive=ops.Use('drive_fractional_delay', capacity=4, **constants)))
    sim.step()
    c = constants
    expected = ops.reference('drive_fractional_delay')(
        History(np.zeros((NENV, 4), np.float32), np.zeros((NENV, 4, 3), np.float32), np.zeros(NENV, np.int32),
                np.zeros(NENV, np.int32)),
        np.zeros(NENV, np.float32), before['ctrl'], c['delay'], TIMESTEP, before['act'],
        np.zeros((NENV, 3), np.float32), RANGES, c['gain'], c['bias'], before['actuator_moment'], linear=True,
        second_order=c['second_order'], tau_rise=c['tau_rise'], tau_release=c['tau_release'], ctrlrange=RANGES,
        omega=c['omega'], damping=c['damping'])
    state = sim.solver('actuation').read()
    after = sim.read('act', 'actuator_force', 'qfrc_actuator')
    assert_array_equal(after['act'], expected.act)
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    # the operator sums its load per drive kind; it is the moment-weighted force, so the law keeps no extra load
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
    np.testing.assert_allclose(after['qfrc_actuator'], expected.qfrc_actuator, rtol=1e-6, atol=1e-6)
    assert_array_equal(state['drive_fractional_delay_act_dot'], expected.act_dot)
    assert_array_equal(state['drive_fractional_delay_delayed'], expected.delayed_ctrl)
    assert_array_equal(state['drive_fractional_delay_time'], expected.history.time)
    assert_array_equal(state['drive_fractional_delay_ctrl'], expected.history.ctrl)
    assert_array_equal(state['drive_fractional_delay_cursor'][:, 0], expected.history.cursor)
    assert_array_equal(state['drive_fractional_delay_length'][:, 0], expected.history.length)


def test_drive_fractional_delay_printed_example_attaches():
    """The call the catalogue prints (CONSTANTS, then EXAMPLE) attaches and steps with second_order false."""
    from neuron_sim.actuation.wiring import drive_fractional_delay as glue

    values = dict(capacity=4, delay=np.float32(.005), second_order=np.zeros(3, bool),
                  gain=np.array([4, 2, 3], np.float32), bias=np.zeros(3, np.float32),
                  tau_rise=np.full(3, .05, np.float32), tau_release=np.full(3, .2, np.float32))
    sim = case(actuation.Options(drive=ops.Use('drive_fractional_delay',
                                               **{name: values[name] for name in (*glue.CONSTANTS, *glue.EXAMPLE)})))
    sim.step()
