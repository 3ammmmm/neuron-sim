"""fem_heat_step_budget as a query: the explicit heat-diffusion step budget of the attached FEM mesh."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML


def test_fem_heat_step_budget_query():
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data))
    sim.step()
    state = sim.solver('fem').read()
    constants = dict(axes=np.eye(3, dtype=np.float32), conductivity=np.array([2, .5, 1], np.float32),
                     nodal_capacity=np.float32(3), max_substeps=4)
    result = sim.query('fem_heat_step_budget', **constants)
    capacity = np.full(state['fixed'].shape, 3, np.float32)
    expected = ops.reference('fem_heat_step_budget')(
        mesh.reference, mesh.tets, constants['axes'], constants['conductivity'], capacity, state['dt'][:, 0], 4,
        fixed=state['fixed'])
    for name, value in expected._asdict().items():
        assert_array_equal(getattr(result, name), value, name)
    assert (result.stable_dt > 0).all()
