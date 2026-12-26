import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_implicit_pd_energy_budget import (GROUPS, held_load, replaced, transmission_inputs,
                                                                     transmission_start)


def test_pd_energy_tank_debits_and_recharges_tanks_in_step():
    name = 'pd_energy_tank'
    inputs = transmission_inputs(name)
    energy = np.array([[.002, .4], [0, .001], [.2, .003]], np.float32)[:NENV]
    inputs[f'{name}_energy'] = energy
    constants = dict(group_slots=GROUPS, capacity=np.float32(1), recovery_ratio=np.float32(.6))
    before = transmission_start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    used = inputs[f'{name}_enabled'] & np.isin(np.arange(3), GROUPS[GROUPS >= 0])
    result = ops.reference(name)(
        before['M'], before['moment'], before['length'], before['qvel'], inputs[f'{name}_target_length'],
        inputs[f'{name}_target_velocity'], inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, GROUPS, energy,
        constants['capacity'], constants['recovery_ratio'], enabled=inputs[f'{name}_enabled'],
        qfrc_applied=held_load(before, used))
    state = sim.solver('actuation').read()
    for field in ('energy', 'demand', 'scale', 'spent', 'braking', 'recovered', 'overflow', 'dissipated',
                  'unlimited_force'):
        assert_array_equal(state[f'{name}_{field}'], getattr(result, field))
    expected = replaced(before, before['slots'], used, result.actuator_force)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected['actuator_force'])
    assert_array_equal(after['qfrc_actuator'], expected['qfrc_actuator'])
    sim.solver('actuation').reset()
    assert_array_equal(sim.solver('actuation').read(f'{name}_energy')[f'{name}_energy'], energy)
