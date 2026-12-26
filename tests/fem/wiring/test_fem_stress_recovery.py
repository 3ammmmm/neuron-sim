"""fem_stress_recovery as a query: Cauchy stress of the current FEM configuration at elements, nodes and points."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.fem.core.fem_tet_deformation import run as tet_deformation
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


def _points(nenv):
    owner = np.array([0, 1, -1])
    weights = np.full((3, 4), .25, np.float32)
    normal = np.broadcast_to(np.array([0, 0, 1], np.float32), (nenv, 3, 3)).copy()
    return owner, weights, normal


def test_fem_stress_recovery_matches_the_next_step_stress():
    """The query's first Piola stress is the one the next elastic step stores for the same positions."""
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data))
    sim.step()
    state = sim.solver('fem').read()
    owner, weights, normal = _points(data.nenv)
    result = sim.query('fem_stress_recovery', owner=owner, weights=weights, normal=normal)
    sim.step()
    stored = sim.solver('fem').read('first_piola')['first_piola']
    gradient, volume, _ = tet_deformation(mesh.reference, mesh.tets, state['position'])
    expected = ops.reference('fem_stress_recovery')(mesh.nnode, mesh.tets, mesh.material_id, volume, gradient,
                                                    stored, state['valid'], owner, weights, normal)
    for name, value in expected._asdict().items():
        if value.dtype.kind == 'f':
            assert_allclose(getattr(result, name), value, rtol=1e-6, atol=1e-6, err_msg=name)
        else:
            assert_array_equal(getattr(result, name), value, name)
    assert result.element_valid.any() and not result.point_valid[:, 2].any()


def test_fem_stress_recovery_without_points():
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data))
    result = sim.query('fem_stress_recovery')
    assert result.point_stress.shape == (data.nenv, 0, 3, 3)
    assert result.element_stress.shape == (data.nenv, mesh.ntet, 3, 3)


def test_fem_stress_recovery_refuses_the_history_advance():
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, history=True))
    with pytest.raises(ValueError, match='history'):
        sim.query('fem_stress_recovery')


def test_fem_stress_recovery_refuses_owner_without_barycentric_weights():
    """Bound points need weights that are barycentric; zero weights would report zero stress marked valid."""
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data))
    with pytest.raises(ValueError, match='weights'):
        sim.query('fem_stress_recovery', owner=[0, 1])
    owner, weights, normal = _points(data.nenv)
    for row in ([.5, .5, .5, 0], [1.5, -.5, 0, 0], [np.nan, .5, .25, .25]):
        weights[1] = row
        with pytest.raises(ValueError, match='barycentric'):
            sim.query('fem_stress_recovery', owner=owner, weights=weights, normal=normal)
    weights[1], weights[2] = .25, 0                  # the point without an owner may hold anything
    result = sim.query('fem_stress_recovery', owner=owner, weights=weights, normal=normal)
    assert result.point_stress.shape == (data.nenv, 3, 3, 3)
