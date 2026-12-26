"""fem_surface_drag as a load term: a uniform stream along x past the moving boundary."""

import numpy as np

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_surface_load import boundary, check_load


def test_fem_surface_drag_term():
    mesh, data = _case()
    faces = boundary(mesh, data).faces
    flow = np.array([1, 0, 0], np.float32)
    constants = dict(faces=faces, flow=flow, density=1.2, normal_coeff=1., tangent_coeff=.1)

    def force(mesh, entry):
        return ops.reference('fem_surface_drag')(entry['position'], entry['velocity'], faces, flow, 1.2, 1.,
                                                 .1).external_force

    check_load('fem_surface_drag', constants, dict(density=0.), force)
