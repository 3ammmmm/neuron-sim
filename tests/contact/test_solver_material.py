"""contact.Options(material=...) and Solver.write refuse material tables whose values are not physical."""

import numpy as np
import pytest

from neuron_sim import contact
from neuron_sim.sim import Sim
from tests.contact.material.test_contact_material_step import _scene

NENV, NGEOM = 3, 6
DEVICES = ['reference', pytest.param('sim', marks=pytest.mark.simulator)]


def table():
    return np.broadcast_to(np.float32([.5, .375]), (NENV, NGEOM, 2)).copy()


def bad_tables():
    """(table, message) pairs; each bad value sits in env 1, geom row 4."""
    cases = []
    for column, value in ((0, 1.5), (0, -.25), (1, -1.), (0, np.nan), (1, np.inf)):
        values = table()
        values[1, 4, column] = value
        cases.append(values)
    return cases


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('case', range(5))
def test_attach_refuses_a_table_that_is_not_physical(device, case):
    sim = Sim(_scene(np.float32, explicit=False), NENV, device, np.float32)
    with pytest.raises(ValueError, match='env 1 geom row 4'):
        sim.attach(contact.Options(material=bad_tables()[case]))


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('case', range(5))
def test_write_refuses_a_table_that_is_not_physical(device, case):
    sim = Sim(_scene(np.float32, explicit=False), NENV, device, np.float32)
    sim.attach(contact.Options(material=table()))
    handle = sim.solver('contact')
    with pytest.raises(ValueError, match='env 1 geom row 4'):
        handle.write(geom_material=bad_tables()[case])
    # nothing was written
    np.testing.assert_array_equal(handle.read('geom_material')['geom_material'], table())


@pytest.mark.parametrize('device', DEVICES)
def test_the_range_ends_are_accepted(device):
    sim = Sim(_scene(np.float32, explicit=False), NENV, device, np.float32)
    values = table()
    values[0, :, 0] = 0
    values[1, :, 0] = 1
    values[2, :, 1] = 0
    sim.attach(contact.Options(material=values))
    sim.solver('contact').write(geom_material=values)
    np.testing.assert_array_equal(sim.solver('contact').read('geom_material')['geom_material'], values)
