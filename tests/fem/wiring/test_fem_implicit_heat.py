import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_aniso_conduction import _stepped


def test_fem_implicit_heat_after_step():
    mesh, _ = _case()
    constants = dict(conductivity=np.float32(1.5), heat_capacity=np.float32(4), iterations=3,
                     source=np.float32(2))
    entry = _stepped()
    state = _stepped(ops.Use('fem_implicit_heat', **constants))
    expected = ops.reference('fem_implicit_heat')(
        mesh.reference, mesh.tets, constants['conductivity'], constants['heat_capacity'], entry['temperature'],
        entry['dt'][:, 0], constants['iterations'], source=constants['source'], fixed=entry['fixed'],
        active=entry['valid'])
    assert_array_equal(state['temperature'], expected.temperature)
    assert_array_equal(state['temperature'][2::3], entry['temperature'][2::3])
