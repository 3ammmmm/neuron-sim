import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected
from tests.actuation.wiring.test_motor_current import MOTOR


def test_drive_electrothermal_derates_windings_on_shared_buses_in_step():
    group = np.array([0, 1, 0])
    source = np.array([2, 3], np.float32)
    constants = dict(MOTOR, current_limit=np.array([1.5, 1, 2], np.float32), ambient=np.float32(25),
                     capacity=np.float32(5), conductance=np.float32(.5), onset=np.float32(80),
                     cutoff=np.float32(120), bus_resistance=np.array([.1, .2], np.float32))
    rng = np.random.default_rng(47)
    current = rng.uniform(-.5, .5, (NENV, 3)).astype(np.float32)
    temperature = rng.uniform(25, 110, (NENV, 3)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_electrothermal', group=group, source_voltage=source,
                                                  **constants),),
                                 initial={'drive_electrothermal_current': current,
                                          'drive_electrothermal_temperature': temperature}))
    sim.step()
    bus = source - np.zeros((NENV, 2), np.float32)
    expected = ops.reference('drive_electrothermal')(
        before['actuator_moment'], before['qvel'], before['actuator_force'], current, temperature, bus, group,
        TIMESTEP, source_voltage=source, enabled=np.asarray(True), **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_electrothermal_current'], expected.current)
    assert_array_equal(state['drive_electrothermal_temperature'], expected.temperature)
    assert_array_equal(state['drive_electrothermal_bus_drop'], source - expected.bus_voltage)
    assert_array_equal(state['drive_electrothermal_bus_current'], expected.bus_current)
    assert_array_equal(state['drive_electrothermal_bad'][:, 0], expected.bad_env)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
