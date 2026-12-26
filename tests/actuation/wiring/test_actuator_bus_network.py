import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, case, entry, projected


def test_actuator_bus_network_drives_from_supply_in_step():
    constants = dict(nnode=3, source_node=np.array([0]), source_voltage=np.float32(12),
                     line_nodes=np.array([[0, 1], [1, 2]]), line_resistance=np.array([.1, .2], np.float32),
                     actuator_node=np.array([1, 2, 2]), actuator_resistance=np.array([1, 1.5, 2], np.float32),
                     current_limit=np.float32(2), torque_constant=np.array([.05, .08, .05], np.float32))
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('actuator_bus_network', **constants),)))
    sim.step()
    constant = constants['torque_constant']
    expected = ops.reference('actuator_bus_network')(
        3, constants['source_node'], np.full((NENV, 1), 12, np.float32), constants['line_nodes'],
        constants['line_resistance'], constants['actuator_node'], constant * extra['actuator_velocity'],
        constants['actuator_resistance'], constants['current_limit'])
    state = sim.solver('actuation').read()
    assert_array_equal(state['actuator_bus_network_current'], expected.actuator_current)
    assert_array_equal(state['actuator_bus_network_node_voltage'], expected.node_voltage)
    assert_array_equal(state['actuator_bus_network_line_current'], expected.line_current)
    assert_array_equal(state['actuator_bus_network_source_power'], expected.source_power)
    force = constant * expected.actuator_current
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], projected(before, force))
