"""Binds the FEM reference mesh, time step and fixed nodes to the explicit heat-diffusion step budget."""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import uniform_dt


def run(reference, tets, dt, fixed, axes, conductivity, nodal_capacity, max_substeps, device):
    """Return the ``FemHeatStepBudget`` record of ``fem_heat_step_budget`` for every environment.

    ``axes`` (orthonormal material axes) and ``conductivity`` (principal values) broadcast to
    (env, tet, 3, 3) and (env, tet, 3); ``nodal_capacity`` broadcasts to (env, node) in the dtype of the
    FEM state. The time step of each environment is ``dt[:, 0]``, and a ``dt`` that is not uniform within an
    environment is refused; fixed nodes hold their temperature.
    """
    dtype = dt.dtype
    capacity = np.array(np.broadcast_to(np.asarray(nodal_capacity, dtype), fixed.shape))
    return ops.run('fem_heat_step_budget', np.asarray(reference, dtype), np.asarray(tets), axes, conductivity,
                   capacity, uniform_dt(dt, 'fem_heat_step_budget'), max_substeps, fixed=fixed, device=device)
