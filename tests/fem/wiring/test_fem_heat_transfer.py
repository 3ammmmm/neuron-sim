import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_aniso_conduction import _stepped


def test_fem_heat_transfer_after_step():
    mesh, _ = _case()
    constants = dict(conductivity=np.float32(1.5), heat_capacity=np.float32(4), heat_flux=np.float32(.25),
                     convection=np.float32(.5), ambient=np.float32(280))
    entry = _stepped()
    state = _stepped(ops.Use('fem_heat_transfer', **constants))
    expected = ops.reference('fem_heat_transfer')(
        mesh.reference, mesh.tets, constants['conductivity'], constants['heat_capacity'], entry['temperature'],
        entry['dt'][:, 0], heat_flux=constants['heat_flux'], convection=constants['convection'],
        ambient=constants['ambient'], fixed=entry['fixed'])
    assert_array_equal(state['temperature'], expected.temperature)
