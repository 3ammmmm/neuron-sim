import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


def test_fem_plastic_heat_term():
    mesh, data = _case()
    mesh.parameters[0, 2] = 1e-4
    term = ops.Use('fem_plastic_heat', heat_fraction=np.float32(.9), heat_capacity=np.float32(3))
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, history=True, terms=(term,)))
    solver = sim.solver('fem')
    entry = solver.read()
    assert_array_equal(entry['previous_equivalent_plastic_strain'], entry['equivalent_plastic_strain'])

    plain = Sim(XML, data.nenv, 'reference')
    plain.attach(fem.Options(mesh, data, history=True))
    plain.step()
    advanced = plain.solver('fem').read()
    material = mesh.parameters[mesh.material_index]
    heat = ops.reference('fem_plastic_heat')(
        mesh.reference, mesh.tets, entry['equivalent_plastic_strain'], advanced['equivalent_plastic_strain'],
        material[:, 2], material[:, 3], np.float32(.9), np.float32(3), advanced['temperature'],
        valid=advanced['valid'] & mesh.plastic[mesh.material_index], fixed=advanced['fixed'])
    assert np.any(heat.nodal_heat)

    sim.step()
    after = solver.read()
    assert_array_equal(after['equivalent_plastic_strain'], advanced['equivalent_plastic_strain'])
    assert_array_equal(after['temperature'], heat.temperature)
    assert_array_equal(after['previous_equivalent_plastic_strain'], advanced['equivalent_plastic_strain'])


def test_fem_plastic_heat_needs_history():
    mesh, data = _case()
    term = ops.Use('fem_plastic_heat', heat_fraction=np.float32(.9), heat_capacity=np.float32(3))
    with pytest.raises(ValueError, match='history=True'):
        Sim(XML, data.nenv, 'reference').attach(fem.Options(mesh, data, terms=(term,)))
