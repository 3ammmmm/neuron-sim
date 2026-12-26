import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_aniso_conduction import _stepped


def test_fem_surface_convection_after_step():
    mesh, _ = _case()
    faces = ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None]).faces
    constants = dict(faces=faces, capacity=np.float32(2), ambient=np.float32(290), coefficient=np.float32(.5),
                     insulated=False)
    entry = _stepped()
    state = _stepped(ops.Use('fem_surface_convection', **constants))
    expected = ops.reference('fem_surface_convection')(
        mesh.tets, faces, entry['position'], entry['temperature'], constants['capacity'], constants['ambient'],
        constants['coefficient'], entry['dt'][:, 0], entry['fixed'], False)
    assert_array_equal(state['temperature'], expected.temperature)
