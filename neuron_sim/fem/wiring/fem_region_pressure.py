"""Binds the current FEM positions to the regional volume penalty and adds its nodal force to the external force of the next advance."""

import numpy as np

from neuron_sim import ops


def run(external_force, reference, tets, position, region, bulk, valid, device):
    """Return ``{'external_force': external_force + nodal_force}`` of ``fem_region_pressure``.

    ``region`` is one integer region index per tetrahedron and ``bulk`` one modulus per region, in the
    dtype of the FEM state. The operator returns the negative gradient of the penalty energy, a force
    on the nodes, so it is added unchanged.
    """
    dtype = position.dtype
    penalty = ops.run('fem_region_pressure', np.asarray(reference, dtype), np.asarray(tets), position,
                      np.asarray(region), np.atleast_1d(np.asarray(bulk, dtype)), valid, device=device)
    return {'external_force': external_force + penalty.nodal_force}
