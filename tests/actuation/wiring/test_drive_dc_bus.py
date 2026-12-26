import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_dc_bus_rations_supply_power_in_step():
    slots = np.array([[0, 2]])
    capacity = np.array([.05], np.float32)
    constants = dict(open_voltage=np.float32(12), resistance=np.float32(.5), drive_budget=np.float32(.3),
                     regen_budget=np.float32(.1), drive_efficiency=np.float32(.9), regen_efficiency=np.float32(.8))
    drawn = np.random.default_rng(71).uniform(0, 1, (NENV, 1)).astype(np.float32) * capacity
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_dc_bus', group_slots=slots, capacity=capacity,
                                                  **constants),),
                                 initial={'drive_dc_bus_drawn': drawn}))
    solver = sim.solver('actuation')
    sim.step()
    expected = ops.reference('drive_dc_bus')(before['actuator_moment'], before['qvel'], before['actuator_force'],
                                             slots, capacity - drawn, capacity, TIMESTEP, enabled=np.asarray(True),
                                             **constants)
    state = solver.read()
    assert_array_equal(state['drive_dc_bus_drawn'], capacity - expected.energy)
    assert_array_equal(state['drive_dc_bus_bus_power'], expected.bus_power)
    assert_array_equal(state['drive_dc_bus_bus_voltage'], expected.bus_voltage)
    assert_array_equal(state['drive_dc_bus_current'], expected.current)
    assert_array_equal(state['drive_dc_bus_loss'], expected.loss)
    force = np.where([True, False, True], expected.actuator_force, before['actuator_force'])
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
    solver.reset()
    assert_array_equal(solver.read('drive_dc_bus_drawn')['drive_dc_bus_drawn'], drawn)
