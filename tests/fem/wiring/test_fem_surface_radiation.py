import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_aniso_conduction import _stepped


def test_fem_surface_radiation_after_step():
    mesh, _ = _case()
    constants = dict(heat_capacity=np.float32(4), emissivity=np.float32(.5), ambient=np.float32(300))
    entry = _stepped()
    state = _stepped(ops.Use('fem_surface_radiation', **constants))
    expected = ops.reference('fem_surface_radiation')(
        mesh.reference, mesh.tets, entry['position'], constants['heat_capacity'], entry['temperature'],
        entry['dt'][:, 0], emissivity=constants['emissivity'], ambient=constants['ambient'], fixed=entry['fixed'])
    assert_array_equal(state['temperature'], expected.temperature)
