"""Binds the current FEM positions, relaxation_strain and relaxation_history to fem_relaxation_heat after a step, one
environment at a time.

The equilibrium moduli are the mesh's Lame parameters of each element's material; branch_lambda, branch_mu and tau
broadcast to (element, branch): each may be a scalar (one branch), a (branch,) row or an (element, branch)
table, and the branch count is the last axis of their common shape.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


def branch_count(branch_lambda, branch_mu, tau):
    """The number of Maxwell branches: the last axis of the common shape, 1 when all three are scalars."""
    try:
        shape = np.broadcast_shapes(*(np.shape(np.atleast_1d(np.asarray(value)))
                                      for value in (branch_lambda, branch_mu, tau)))
    except ValueError:
        raise ValueError('fem_relaxation_heat: branch_lambda, branch_mu and tau must broadcast to (element, '
                         f'branch); got shapes {np.shape(branch_lambda)}, {np.shape(branch_mu)}, '
                         f'{np.shape(tau)}') from None
    return shape[-1]


@_rows.held('temperature', writes=('relaxation_strain', 'relaxation_history', 'temperature'))
def run(reference, tets, position, relaxation_strain, relaxation_history, temperature, dt, lame_lambda, lame_mu,
        material_index, valid, fixed, branch_lambda, branch_mu, tau, heat_capacity, heat_fraction, device):
    nenv, ntet, dtype = len(temperature), len(tets), position.dtype
    shape = (ntet, branch_count(branch_lambda, branch_mu, tau))
    branch_lambda, branch_mu, tau = (np.ascontiguousarray(np.broadcast_to(np.asarray(value, dtype), shape))
                                     for value in (branch_lambda, branch_mu, tau))
    lame_lambda, lame_mu = (np.asarray(value, dtype)[material_index] for value in (lame_lambda, lame_mu))
    capacity = np.broadcast_to(np.asarray(heat_capacity, dtype), (nenv, ntet))
    strain, history, heated = relaxation_strain.copy(), relaxation_history.copy(), temperature.copy()
    for env in range(nenv):
        row = slice(env, env + 1)
        result = ops.run('fem_relaxation_heat', reference, tets, position[row], relaxation_strain[row],
                         relaxation_history[row], lame_lambda, lame_mu, branch_lambda, branch_mu, tau, temperature[row],
                         capacity[row], dt[env, 0], heat_fraction=heat_fraction, fixed=fixed[row], valid=valid[row],
                         device=device)
        strain[row], history[row], heated[row] = result.strain, result.history, result.temperature
    return {'relaxation_strain': strain, 'relaxation_history': history, 'temperature': heated}
