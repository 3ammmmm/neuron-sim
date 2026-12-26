"""Binds the current FEM velocity and materials to Rayleigh damping and adds its nodal force to the external force of the next advance."""

import numpy as np

from neuron_sim import ops


def run(external_force, reference, tets, velocity, density, lame_lambda, lame_mu, material_index, alpha, beta,
        valid, fixed, device):
    """Return ``{'external_force': external_force + nodal_force}`` of ``fem_rayleigh_loss``.

    Materials are taken per tetrahedron from the model table (``lame_lambda[material_index]``), in the
    dtype of the FEM state; ``alpha`` and ``beta`` broadcast to (env, tet). The operator returns the
    damping force acting on the nodes, so it is added unchanged.
    """
    dtype = velocity.dtype
    damping = ops.run('fem_rayleigh_loss', np.asarray(reference, dtype), np.asarray(tets), velocity, density,
                      np.asarray(lame_lambda, dtype)[material_index], np.asarray(lame_mu, dtype)[material_index],
                      alpha, beta, valid, fixed, device=device)
    return {'external_force': external_force + damping.nodal_force}
