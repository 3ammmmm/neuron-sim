import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_power_group_batch_settles_supply_groups_in_step():
    group_id = np.array([7, 3])
    actuator_group = np.array([7, -1, 7])
    constants = dict(initial_energy=np.float32(.02), capacity=np.float32(.05), open_voltage=np.float32(12),
                     resistance=np.float32(.5), drive_budget=np.float32(.3), regen_budget=np.float32(.1),
                     drive_efficiency=np.float32(.9), regen_efficiency=np.float32(.8))
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('power_group_batch', group_id=group_id,
                                                  actuator_group=actuator_group, **constants),)))
    solver = sim.solver('actuation')
    sim.step()
    c = constants
    expected = ops.reference('power_group_batch')(
        before['actuator_moment'], before['qvel'], before['actuator_force'], np.tile(group_id, (NENV, 1)),
        np.tile(actuator_group, (NENV, 1)), c['initial_energy'], c['capacity'], TIMESTEP, c['open_voltage'],
        c['resistance'], c['drive_budget'], c['regen_budget'], c['drive_efficiency'], c['regen_efficiency'],
        np.asarray(True))
    state = solver.read()
    assert_array_equal(state['power_group_batch_primed'], np.ones((NENV, 1), dtype=bool))
    assert_array_equal(state['power_group_batch_energy'], expected.state.energy)
    assert_array_equal(state['power_group_batch_bus_voltage'], expected.state.bus_voltage)
    assert_array_equal(state['power_group_batch_current'], expected.state.current)
    assert_array_equal(state['power_group_batch_draw'], expected.draw)
    assert_array_equal(state['power_group_batch_regen'], expected.regen)
    assert_array_equal(state['power_group_batch_unmet'], expected.unmet)
    assert_array_equal(state['power_group_batch_rejected'], expected.rejected)
    force = np.where([True, False, True], expected.bus.actuator_force, before['actuator_force'])
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
    solver.reset()
    assert not solver.read('power_group_batch_primed')['power_group_batch_primed'].any()
