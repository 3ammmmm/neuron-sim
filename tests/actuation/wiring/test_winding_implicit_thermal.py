import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_winding_implicit_thermal_solves_current_and_temperature_in_step():
    constants = dict(MOTOR, reference_temperature=np.float32(20), temperature_coefficient=np.float32(.004),
                     ambient=np.float32(25), capacity=np.array([5, 8, 6], np.float32), conductance=np.float32(.5))
    rng = np.random.default_rng(53)
    current = rng.uniform(-.5, .5, (NENV, 3)).astype(np.float32)
    temperature = rng.uniform(25, 90, (NENV, 3)).astype(np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('winding_implicit_thermal', **constants),),
                                 initial={'winding_implicit_thermal_current': current,
                                          'winding_implicit_thermal_temperature': temperature}))
    sim.step()
    expected = ops.reference('winding_implicit_thermal')(
        before['actuator_force'], extra['actuator_velocity'], current, temperature, TIMESTEP, **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state['winding_implicit_thermal_current'], expected.current)
    assert_array_equal(state['winding_implicit_thermal_temperature'], expected.temperature)
    assert_array_equal(state['winding_implicit_thermal_resistance'], expected.resistance)
    assert_array_equal(state['winding_implicit_thermal_heat'], expected.heat)
    assert_array_equal(state['winding_implicit_thermal_valid'], expected.valid)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.torque)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.torque))
