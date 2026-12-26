"""Binds the current FEM positions, densities, materials and time step to the elastic-wave stable step plan."""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import uniform_dt


def run(position, tets, density, lame_lambda, lame_mu, material_index, valid, dt, max_substeps, device,
        safety=1.0):
    """Return the ``FemStableStep`` record of ``fem_stable_step`` for every environment.

    The active elements are the valid ones; materials are taken per tetrahedron from the model table in
    the dtype of the FEM state; the time step of each environment is ``dt[:, 0]``, and a ``dt`` that is not
    uniform within an environment is refused. ``max_substeps`` is the integer substep budget and ``safety``
    the factor in (0, 1] on the element transit time.
    """
    dtype = position.dtype
    return ops.run('fem_stable_step', position, np.asarray(tets), density,
                   np.asarray(lame_lambda, dtype)[material_index], np.asarray(lame_mu, dtype)[material_index],
                   valid, uniform_dt(dt, 'fem_stable_step'), max_substeps, safety, device=device)
