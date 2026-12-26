import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


def _stepped(*terms):
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=terms))
    sim.step()
    return sim.solver('fem').read()


def test_fem_aniso_conduction_after_step():
    mesh, _ = _case()
    constants = dict(axes=np.eye(3, dtype=np.float32), conductivity=np.array([2, .5, 1], np.float32),
                     nodal_capacity=np.float32(3))
    entry = _stepped()
    state = _stepped(ops.Use('fem_aniso_conduction', **constants))
    expected = ops.reference('fem_aniso_conduction')(
        mesh.reference, mesh.tets, entry['position'], constants['axes'], constants['conductivity'],
        constants['nodal_capacity'], entry['temperature'], entry['dt'][:, 0], fixed=entry['fixed'])
    assert_array_equal(state['temperature'], expected.temperature)
    assert_array_equal(state['position'], entry['position'])


def test_heat_term_refuses_a_dt_not_uniform_per_environment():
    """A heat term takes one step per environment: a dt that differs between nodes is refused at attach and on
    write, instead of reading node 0's step."""
    import pytest

    constants = dict(axes=np.eye(3, dtype=np.float32), conductivity=np.array([2, .5, 1], np.float32),
                     nodal_capacity=np.float32(3))
    term = ops.Use('fem_aniso_conduction', **constants)
    mesh, data = _case()
    data.dt[:, 0] = 0
    with pytest.raises(ValueError, match='uniform within each environment'):
        Sim(XML, data.nenv, 'reference').attach(fem.Options(mesh, data, terms=(term,)))
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(term,)))
    dt = sim.solver('fem').read('dt')['dt']
    dt[:, 1] = 0
    with pytest.raises(ValueError, match='uniform within each environment'):
        sim.solver('fem').write(dt=dt)
