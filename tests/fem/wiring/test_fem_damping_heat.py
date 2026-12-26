import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_aniso_conduction import _stepped

CAPACITIES = pytest.mark.parametrize('capacity', [np.float32(2), np.arange(1, 7, dtype=np.float32)],
                                     ids=['scalar', 'per-node'])


def _expected(mesh, constants, entry):
    return ops.reference('fem_damping_heat')(
        mesh.reference, mesh.tets, entry['position'], entry['velocity'], mesh.bulk[mesh.material_index],
        mesh.shear[mesh.material_index], constants['conversion'], constants['nodal_capacity'], entry['temperature'],
        entry['dt'][:, 0], entry['valid'])


def _stepped_on(device, *terms):
    mesh, data = _case()
    sim = Sim(XML, data.nenv, device)
    sim.attach(fem.Options(mesh, data, terms=terms))
    sim.step()
    return sim.solver('fem').read()


@CAPACITIES
def test_fem_damping_heat_after_step(capacity):
    mesh, _ = _case()
    constants = dict(conversion=np.float32(.75), nodal_capacity=capacity)
    entry = _stepped()
    state = _stepped(ops.Use('fem_damping_heat', **constants))
    expected = _expected(mesh, constants, entry)
    assert_array_equal(state['temperature'], expected.temperature)
    assert_array_equal(state['velocity'], entry['velocity'])


@pytest.mark.simulator
@CAPACITIES
def test_fem_damping_heat_on_the_simulator(capacity):
    """The kernel heats the mesh as the reference does: same nodal capacity, same temperature."""
    mesh, _ = _case()
    constants = dict(conversion=np.float32(.75), nodal_capacity=capacity)
    term = ops.Use('fem_damping_heat', **constants)
    entry = _stepped_on('sim')
    state = _stepped_on('sim', term)
    expected = _expected(mesh, constants, entry)
    assert np.any(expected.nodal_heat > 0)
    assert_array_equal(state['position'], entry['position'])
    bound = 16 * np.finfo(np.float32).eps
    error = np.abs(state['temperature'] - expected.temperature.astype(np.float64))
    assert np.all(error <= bound * (1 + np.abs(expected.temperature))), error.max()
    cpu = _stepped_on('reference', term)
    assert_allclose(state['temperature'], cpu['temperature'], rtol=1e-4, atol=1e-6)
