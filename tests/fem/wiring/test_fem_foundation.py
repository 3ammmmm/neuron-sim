"""fem_foundation as a load term: one support sample on every boundary face."""

import numpy as np

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_surface_load import boundary, check_load


def test_fem_foundation_term():
    mesh, data = _case()
    faces = boundary(mesh, data).faces
    weights = np.tile(np.array([.25, .25, .5], np.float32), (len(faces), 1))
    support = (mesh.reference[faces] * weights[..., None]).sum(axis=1)
    constants = dict(faces=faces, weights=weights, area=.25, support_reference=support,
                     support_displacement=np.array([0, 0, .01], np.float32), support_velocity=0., stiffness=50.,
                     damping=2.)

    def force(mesh, entry):
        return ops.reference('fem_foundation')(faces, weights, .25, entry['position'], entry['velocity'], support,
                                               constants['support_displacement'], 0., 50., 2.).external_force

    check_load('fem_foundation', constants, dict(stiffness=0., damping=0.), force)
