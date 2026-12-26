import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML

CONSTANTS = dict(branch_lambda=np.array([[1, .5], [2, .25]], np.float32),
                 branch_mu=np.array([[.5, 1], [1, .75]], np.float32),
                 tau=np.array([[.01, .1], [.02, .2]], np.float32), heat_capacity=np.float32(4),
                 heat_fraction=np.float32(.8))


def test_fem_relaxation_heat_after_step():
    mesh, data = _case()
    plain = Sim(XML, data.nenv, 'reference')
    plain.attach(fem.Options(mesh, data))
    plain.step()
    entry = plain.solver('fem').read()

    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_relaxation_heat', **CONSTANTS),)))
    solver = sim.solver('fem')
    start = solver.read('relaxation_strain', 'relaxation_history')
    assert start['relaxation_history'].shape == (data.nenv, 2, 2, 3, 3)
    assert not np.any(start['relaxation_strain']) and not np.any(start['relaxation_history'])
    sim.step()
    state = solver.read()

    expected = ops.reference('fem_relaxation_heat')(
        mesh.reference, mesh.tets, entry['position'], start['relaxation_strain'], start['relaxation_history'],
        mesh.lame_lambda[mesh.material_index], mesh.lame_mu[mesh.material_index], CONSTANTS['branch_lambda'],
        CONSTANTS['branch_mu'], CONSTANTS['tau'], entry['temperature'], CONSTANTS['heat_capacity'],
        entry['dt'][0, 0], heat_fraction=CONSTANTS['heat_fraction'], fixed=entry['fixed'], valid=entry['valid'])
    assert np.any(expected.temperature != entry['temperature'])
    assert_allclose(state['relaxation_strain'], expected.strain, rtol=1e-6, atol=0)
    assert_allclose(state['relaxation_history'], expected.history, rtol=1e-6, atol=0)
    assert_allclose(state['temperature'], expected.temperature, rtol=1e-6, atol=0)
    assert_array_equal(state['position'], entry['position'])

    sim.reset()
    after = solver.read('relaxation_strain', 'relaxation_history')
    assert not np.any(after['relaxation_strain']) and not np.any(after['relaxation_history'])


def test_fem_relaxation_heat_scalar_constants_are_one_branch():
    mesh, data = _case()
    plain = Sim(XML, data.nenv, 'reference')
    plain.attach(fem.Options(mesh, data))
    plain.step()
    entry = plain.solver('fem').read()

    constants = dict(branch_lambda=np.float32(1), branch_mu=np.float32(.5), tau=np.float32(.1),
                     heat_capacity=np.float32(4), heat_fraction=np.float32(1))
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_relaxation_heat', **constants),)))
    solver = sim.solver('fem')
    start = solver.read('relaxation_strain', 'relaxation_history')
    assert start['relaxation_history'].shape == (data.nenv, len(mesh.tets), 1, 3, 3)
    sim.step()
    state = solver.read()

    table = np.ones((len(mesh.tets), 1), np.float32)
    expected = ops.reference('fem_relaxation_heat')(
        mesh.reference, mesh.tets, entry['position'], start['relaxation_strain'], start['relaxation_history'],
        mesh.lame_lambda[mesh.material_index], mesh.lame_mu[mesh.material_index], table * constants['branch_lambda'],
        table * constants['branch_mu'], table * constants['tau'], entry['temperature'], constants['heat_capacity'],
        entry['dt'][0, 0], heat_fraction=constants['heat_fraction'], fixed=entry['fixed'], valid=entry['valid'])
    assert_allclose(state['relaxation_history'], expected.history, rtol=1e-6, atol=0)
    assert_allclose(state['temperature'], expected.temperature, rtol=1e-6, atol=0)


def test_fem_relaxation_heat_branch_count():
    from neuron_sim.fem.wiring.fem_relaxation_heat import branch_count
    assert branch_count(1., .5, .1) == 1
    assert branch_count(1., .5, np.array([.1, .2, .3])) == 3
    assert branch_count(np.ones((4, 2)), .5, .1) == 2
    try:
        branch_count(np.ones(2), .5, np.ones(3))
    except ValueError as error:
        assert 'broadcast to (element, branch)' in str(error)
    else:
        raise AssertionError('mismatched branch counts were accepted')
