"""Binds tension-only fiber reinforcement to the current FEM positions and adds its nodal force to the external load.

Elements that are not valid in an environment add no force there.
"""

import numpy as np

from neuron_sim import ops


def run(external_force, reference, tets, position, valid, direction, stiffness, prestretch, device):
    count, dtype = len(tets), position.dtype
    fiber = ops.run('fem_fiber', reference, tets, position,
                    np.broadcast_to(np.asarray(direction, dtype), (count, 3)),
                    np.broadcast_to(np.asarray(stiffness, dtype), (count,)),
                    np.broadcast_to(np.asarray(prestretch, dtype), (count,)), device=device)
    force = external_force.copy()
    np.add.at(force, (slice(None), tets), np.where(valid[..., None, None], fiber.element_force, 0))
    return {'external_force': force}
