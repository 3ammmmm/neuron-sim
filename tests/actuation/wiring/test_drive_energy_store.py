import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_energy_store_exchanges_reservoir_energy_in_step():
    slots = np.array([[0, 1], [2, -1]])
    capacity = np.array([.02, .01], np.float32)
    constants = dict(charge_limit=np.float32(.5), discharge_limit=np.float32(.8),
                     charge_efficiency=np.float32(.9), discharge_efficiency=np.float32(.85))
    energy = np.random.default_rng(79).uniform(0, 1, (NENV, 2)).astype(np.float32) * capacity
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_energy_store', group_slots=slots, capacity=capacity,
                                                  **constants),),
                                 initial={'drive_energy_store_energy': energy}))
    sim.step()
    expected = ops.reference('drive_energy_store')(
        before['actuator_moment'], before['qvel'], before['actuator_force'], slots, energy, capacity,
        constants['charge_limit'], constants['discharge_limit'], TIMESTEP, bypass=np.asarray(False),
        charge_efficiency=constants['charge_efficiency'], discharge_efficiency=constants['discharge_efficiency'])
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_energy_store_energy'], expected.energy)
    assert_array_equal(state['drive_energy_store_charge_power'], expected.charge_power)
    assert_array_equal(state['drive_energy_store_discharge_power'], expected.discharge_power)
    assert_array_equal(state['drive_energy_store_loss'], expected.loss)
    assert_array_equal(state['drive_energy_store_unmet_force'], expected.unmet_force)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
