"""rigid_cloth_cable_heat on the joined cloth-cable link, against the operator on the state both topics just
advanced to and the body and junction temperatures the link carries."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cloth_cable_heat import joined
from tests.coupling.wiring.test_cloth_pbd_heat import NENV

BINDINGS = np.array([[1, 0, 1, 2, 1, 2], [1, 1, 0, 3, 3, 4]])
CONSTANTS = dict(bindings=BINDINGS, weights=np.array([.25, .25, .5], np.float32), coordinate=np.float32(.25),
                 conductance=np.array([2., 1., 3.], np.float32), rigid_capacity=5., cloth_capacity=2.,
                 cable_capacity=3., junction_capacity=.5, body_temperature=np.array([0., 400.], np.float32),
                 junction_temperature=np.float32(300.))


@pytest.mark.simulator
def test_rigid_cloth_cable_heat():
    plain, heated = joined(), joined(ops.Use('rigid_cloth_cable_heat', **CONSTANTS))
    kept = heated.solver('coupling').read('junction_body_temperature', 'junction_temperature')
    body, junction = kept['junction_body_temperature'], kept['junction_temperature']
    assert np.all(body[:, 1] == 400) and np.all(junction == 300)
    plain.step()
    heated.step()
    cloth = plain.solver('cloth').read('cloth_temperature')['cloth_temperature']
    grid = plain.solver('cable').read('cable_node_temperature')['cable_node_temperature']
    constants = {name: value for name, value in CONSTANTS.items()
                 if name not in ('body_temperature', 'junction_temperature')}
    expected = ops.reference('rigid_cloth_cable_heat')(body, cloth, grid.reshape(NENV, -1), junction,
                                                       dt=np.float32(cases.DT), **constants)
    assert np.any(expected.junction_heat != 0)
    close(heated.solver('cloth').read('cloth_temperature')['cloth_temperature'], expected.cloth.temperature)
    close(heated.solver('cable').read('cable_node_temperature')['cable_node_temperature'],
          expected.cable.temperature.reshape(grid.shape))
    kept = heated.solver('coupling').read('junction_body_temperature', 'junction_temperature')
    close(kept['junction_body_temperature'], expected.rigid.temperature)
    close(kept['junction_temperature'], expected.junction_temperature)


@pytest.mark.simulator
@pytest.mark.parametrize('field', ['cloth_temperature', 'junction_body_temperature', 'junction_temperature'])
def test_a_nan_cloth_body_or_junction_temperature_holds_its_row(field):
    """A NaN in environment 1 (a cloth temperature on a bound node, a body or a junction temperature) neither stops
    the batch nor exchanges: the cloth, cable, body and junction temperatures of that row stay as they were, and
    the other rows exchange as in the run without it."""
    from tests.coupling.wiring.test_cloth_cable_coupling import call

    use = ops.Use('rigid_cloth_cable_heat', **CONSTANTS)
    clean, held = joined(use), joined(use)
    solver = held.solver('cloth' if field == 'cloth_temperature' else 'coupling')
    value = solver.read(field)[field]
    value[1, int(BINDINGS[0, 0]) if field == 'junction_body_temperature' else 0] = np.nan
    solver.write(**{field: value})

    def temperatures_of(sim):
        kept = sim.solver('coupling').read('junction_body_temperature', 'junction_temperature')
        return (sim.solver('cloth').read('cloth_temperature')['cloth_temperature'],
                sim.solver('cable').read('cable_node_temperature')['cable_node_temperature'],
                kept['junction_body_temperature'], kept['junction_temperature'])

    before, start = temperatures_of(held), temperatures_of(clean)
    call(clean, use)
    call(held, use)
    for kept, new, want in zip(before, temperatures_of(held), temperatures_of(clean), strict=True):
        np.testing.assert_array_equal(new[1], kept[1])
        close(new[[0, 2]], want[[0, 2]])
    assert not np.array_equal(temperatures_of(clean)[3][1], start[3][1])
