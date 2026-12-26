"""fem_hydrostatic_face as a load term: a still liquid below the plane z = 0.5."""

import numpy as np

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_surface_load import boundary, check_load


def test_fem_hydrostatic_face_term():
    mesh, data = _case()
    faces = boundary(mesh, data).faces
    point, normal = np.array([0, 0, .5], np.float32), np.array([0, 0, 1], np.float32)
    constants = dict(faces=faces, plane_point=point, plane_normal=normal, density=2., gravity=9.81)

    def force(mesh, entry):
        return ops.reference('fem_hydrostatic_face')(faces, entry['position'], point, normal, 2.,
                                                     9.81).external_force

    check_load('fem_hydrostatic_face', constants, dict(density=0.), force)
