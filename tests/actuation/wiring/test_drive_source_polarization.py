import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_source_polarization_curtails_drive_power_in_step():
    slots = np.array([[0, 1, 2]])
    constants = dict(open_voltage=np.float32(12), resistance=np.float32(.4), polarization_resistance=np.float32(.2),
                     time_constant=np.float32(.5), voltage_min=np.float32(9), voltage_max=np.float32(13),
                     discharge_limit=np.float32(.05), charge_limit=np.float32(.02))
    polarization = np.random.default_rng(73).uniform(0, .5, (NENV, 1)).astype(np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('drive_source_polarization', group_slots=slots, **constants),),
                                 initial={'drive_source_polarization_polarization': polarization}))
    sim.step()
    velocity = extra['actuator_velocity']
    requested = before['actuator_force'] * velocity
    expected = ops.reference('drive_source_polarization')(requested, slots, polarization, TIMESTEP, **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_source_polarization_polarization'], expected.history)
    assert_array_equal(state['drive_source_polarization_bus_power'], expected.bus_power)
    assert_array_equal(state['drive_source_polarization_bus_voltage'], expected.bus_voltage)
    assert_array_equal(state['drive_source_polarization_current'], expected.current)
    assert_array_equal(state['drive_source_polarization_unmet_power'], expected.unmet_power)
    delivered = expected.electrical_power
    force = np.where(delivered != requested,
                     np.divide(delivered, velocity, out=np.zeros_like(delivered), where=velocity != 0),
                     before['actuator_force'])
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
