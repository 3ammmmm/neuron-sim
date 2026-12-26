"""fem_stable_step as a query: the stable explicit step plan of the current FEM state."""

from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


def test_fem_stable_step_query():
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data))
    sim.step()
    state = sim.solver('fem').read()
    reference = ops.reference('fem_stable_step')
    lam, mu = mesh.lame_lambda[mesh.material_index], mesh.lame_mu[mesh.material_index]
    for safety in (None, .5):
        arguments = {} if safety is None else {'safety': safety}
        result = sim.query('fem_stable_step', max_substeps=8, **arguments)
        expected = reference(state['position'], mesh.tets, state['density'], lam, mu, state['valid'],
                             state['dt'][:, 0], 8, **arguments)
        for name, value in expected._asdict().items():
            assert_array_equal(getattr(result, name), value, name)
    assert (result.limiting_element[~state['valid'].any(axis=1)] == -1).all()


def test_fem_stable_step_refuses_a_dt_not_uniform_per_environment():
    """The elastic advance holds node 0 by its zero dt; the query takes one step per environment and refuses."""
    import pytest

    mesh, data = _case()
    data.dt[:, 0] = 0
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data))
    sim.step()
    with pytest.raises(ValueError, match='uniform within each environment'):
        sim.query('fem_stable_step', max_substeps=8)
