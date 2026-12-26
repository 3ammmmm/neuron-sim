import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_drive_current_slew_limits_winding_current_rate_in_step():
    constants = dict(MOTOR, voltage_limit=np.array([2, 3, 2], np.float32),
                     current_limit=np.array([1.5, 1, 2], np.float32), rise=np.float32(20), fall=np.float32(40))
    enabled = np.array([True, True, False])
    previous = np.random.default_rng(19).uniform(-.5, .5, (NENV, 3)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_current_slew', enabled=enabled, **constants),),
                                 initial={'drive_current_slew_history': previous}))
    sim.step()
    expected = ops.reference('drive_current_slew')(before['actuator_moment'], before['qvel'],
                                                   before['actuator_force'], previous, TIMESTEP,
                                                   *constants.values(), enabled=enabled, reset=False)
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_current_slew_history'], expected.history)
    assert_array_equal(state['drive_current_slew_current'], expected.current)
    assert_array_equal(state['drive_current_slew_voltage'], expected.voltage)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
