import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_regen_diversion_routes_braking_power_in_step():
    slots = np.array([[0, 2]])
    constants = dict(capacity=np.float32(.03), charge_limit=np.float32(.4), dump_limit=np.float32(.2),
                     ambient=np.float32(25), heat_capacity=np.float32(5), conductance=np.float32(.2),
                     onset=np.float32(80), cutoff=np.float32(120))
    rng = np.random.default_rng(83)
    energy = rng.uniform(0, .03, (NENV, 1)).astype(np.float32)
    temperature = rng.uniform(25, 110, (NENV, 1)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('regen_diversion', group_slots=slots, **constants),),
                                 initial={'regen_diversion_energy': energy,
                                          'regen_diversion_temperature': temperature}))
    sim.step()
    c = constants
    expected = ops.reference('regen_diversion')(
        before['actuator_moment'], before['qvel'], before['actuator_force'], slots, energy, c['capacity'],
        c['charge_limit'], c['dump_limit'], temperature, TIMESTEP, c['ambient'], c['heat_capacity'],
        c['conductance'], c['onset'], c['cutoff'])
    listed = np.array([True, False, True])
    state = sim.solver('actuation').read()
    assert_array_equal(state['regen_diversion_energy'], expected.energy)
    assert_array_equal(state['regen_diversion_temperature'], expected.temperature)
    assert_array_equal(state['regen_diversion_unmet_force'], np.where(listed, expected.unmet_force, 0))
    assert_array_equal(state['regen_diversion_shared_power'], expected.shared_power)
    assert_array_equal(state['regen_diversion_supply_power'], expected.supply_power)
    assert_array_equal(state['regen_diversion_charge_power'], expected.charge_power)
    assert_array_equal(state['regen_diversion_dump_power'], expected.dump_power)
    force = np.where(listed, expected.actuator_force, before['actuator_force'])
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
