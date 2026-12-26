"""fem_fiber as a load term: x-direction fibers, prestretched, in the valid tetrahedra of each environment."""

import numpy as np

from neuron_sim import ops
from tests.fem.wiring.test_fem_surface_load import check_load


def test_fem_fiber_term():
    constants = dict(direction=np.array([1, 0, 0], np.float32), stiffness=30., prestretch=1.05)

    def force(mesh, entry):
        count, dtype = len(mesh.tets), entry['position'].dtype
        fiber = ops.reference('fem_fiber')(
            mesh.reference, mesh.tets, entry['position'], np.broadcast_to(constants['direction'], (count, 3)),
            np.full(count, 30., dtype), np.full(count, 1.05, dtype))
        nodal = np.zeros_like(entry['position'])
        np.add.at(nodal, (slice(None), mesh.tets), np.where(entry['valid'][..., None, None], fiber.element_force, 0))
        assert np.any(fiber.nodal_force[~entry['valid'].any(1)]) and not np.any(nodal[~entry['valid'].any(1)])
        return nodal

    check_load('fem_fiber', constants, dict(stiffness=0.), force)
