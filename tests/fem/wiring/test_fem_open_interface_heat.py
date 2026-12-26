import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML

CONSTANTS = dict(nodes_a=np.array([[0, 1, 2], [2, 0, 1]], np.int32), weights_a=np.array([.2, .3, .5], np.float32),
                 nodes_b=np.array([[3, 4, 5], [5, 4, 3]], np.int32), weights_b=np.array([.6, .4, 0], np.float32),
                 capacity=np.float32(2), area=np.float32(1), resistance=np.float32(.5), cutoff=np.float32(.1),
                 residual=np.float32(.25), opening=np.array([0, .05], np.float32), damage=np.array([0, .5], np.float32))


def test_fem_open_interface_heat_after_step():
    mesh, data = _case()
    plain = Sim(XML, data.nenv, 'reference')
    plain.attach(fem.Options(mesh, data))
    plain.step()
    entry = plain.solver('fem').read()

    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_open_interface_heat', **CONSTANTS),)))
    solver = sim.solver('fem')
    start = solver.read('interface_opening', 'interface_damage')
    assert_array_equal(start['interface_opening'], np.broadcast_to(CONSTANTS['opening'], (data.nenv, 2)))
    assert_array_equal(start['interface_damage'], np.broadcast_to(CONSTANTS['damage'], (data.nenv, 2)))
    sim.step()
    state = solver.read()

    side = ops.reference('fem_open_interface_heat', 'BoundHeatSide')
    result = ops.reference('fem_open_interface_heat')(
        side(CONSTANTS['nodes_a'], CONSTANTS['weights_a'], entry['temperature'], CONSTANTS['capacity']),
        side(CONSTANTS['nodes_b'], CONSTANTS['weights_b'], entry['temperature'], CONSTANTS['capacity']),
        start['interface_opening'], start['interface_damage'], CONSTANTS['area'], CONSTANTS['resistance'],
        entry['dt'][:, 0], cutoff=CONSTANTS['cutoff'], residual=CONSTANTS['residual'])
    expected = np.concatenate((result.temperature_a[:, :3], result.temperature_b[:, 3:]), axis=1)
    assert np.any(expected != entry['temperature'])
    assert_array_equal(state['temperature'], expected)
    assert_array_equal(state['position'], entry['position'])

    solver.write(interface_opening=np.full((data.nenv, 2), CONSTANTS['cutoff'], np.float32))
    sim.step()
    assert_array_equal(solver.read('temperature')['temperature'], state['temperature'])
