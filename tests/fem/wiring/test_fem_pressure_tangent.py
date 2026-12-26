"""fem_pressure_tangent as a load term: follower pressure on every boundary face."""

import numpy as np

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_surface_load import boundary, check_load


def test_fem_pressure_tangent_term():
    mesh, data = _case()
    faces = boundary(mesh, data).faces

    def force(mesh, entry):
        position = entry['position']
        return ops.reference('fem_pressure_tangent')(faces, position, np.zeros_like(position), 2.).external_force

    check_load('fem_pressure_tangent', dict(faces=faces, pressure=2.), dict(pressure=0.), force)
