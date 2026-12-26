"""fem_thermal_strain as the stress option, and the checks every stress option of this folder shares."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


def masked(valid, *arrays):
    """The ``(env, tet, ...)`` arrays with the slots of elements that are not valid set to zero."""
    return tuple(np.where(valid.reshape(valid.shape + (1,) * (value.ndim - 2)), value, 0) for value in arrays)


def per_tet(mesh, name):
    return getattr(mesh, name)[mesh.material_index]


def check_stress(stress, expected_of):
    """Step once with ``Options(stress=stress)`` and compare with the operator on the entry state.

    ``expected_of(mesh, entry)`` returns ``(element_force, strain, second_piola, first_piola, fields)``
    of the operator on the entry state, the four arrays zero on elements that are not valid, and
    ``fields`` the term fields it advances. The step must move the nodes as the explicit advance does
    with that element force in place of the StVK one.
    """
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, stress=stress))
    solver = sim.solver('fem')
    entry = solver.read()
    force, strain, second, first, fields = expected_of(mesh, entry)
    assert np.any(force != 0)
    sim.step()
    after = solver.read()
    expected = dict(elastic_force=force, strain=strain, second_piola=second, first_piola=first, **fields)
    for name, value in expected.items():
        assert_array_equal(after[name], value, err_msg=name)

    viscous = ops.reference('fem_viscous_force')(mesh.reference, mesh.tets, entry['position'], entry['velocity'],
                                                 per_tet(mesh, 'bulk'), per_tet(mesh, 'shear'), entry['valid'])
    load = ops.reference('fem_mass_load')(mesh.reference, mesh.tets, entry['density'], entry['acceleration'],
                                          entry['valid'], entry['fixed'])
    nodal = ops.reference('fem_nodal_step')(mesh.tets, force + viscous.element_force, entry['valid'],
                                            load.nodal_load, load.inv_mass, entry['fixed'], entry['position'],
                                            entry['velocity'], entry['dt'])
    for name in ('position', 'velocity', 'internal_force'):
        assert_array_equal(after[name], getattr(nodal, name), err_msg=name)
    assert not np.any(after['external_force'])
    return mesh, entry, after


def test_fem_thermal_strain_stress():
    constants = dict(reference_temperature=np.float32(271), alpha=np.float32(1e-3))

    def expected(mesh, entry):
        result = ops.reference('fem_thermal_strain')(
            mesh.reference, mesh.tets, entry['position'], entry['temperature'], np.full(2, 271, np.float32),
            np.full(2, 1e-3, np.float32), per_tet(mesh, 'lame_lambda'), per_tet(mesh, 'lame_mu'), entry['fixed'])
        return (*masked(entry['valid'], result.element_force, result.elastic_strain, result.second_piola,
                        result.first_piola), {})

    check_stress(ops.Use('fem_thermal_strain', **constants), expected)


def test_stress_option_refusals():
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    with pytest.raises(ValueError, match='constants'):
        sim.attach(fem.Options(mesh, data, stress=ops.Use('fem_thermal_strain', alpha=np.float32(1e-3))))
    with pytest.raises(ValueError, match='Options\\(stress'):
        sim.attach(fem.Options(mesh, data, terms=('fem_thermal_strain',)))
    with pytest.raises(ValueError, match='history=True'):
        sim.attach(fem.Options(mesh, data, history=True, stress=ops.Use(
            'fem_thermal_strain', reference_temperature=np.float32(271), alpha=np.float32(1e-3))))
