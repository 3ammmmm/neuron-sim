"""Effective mass along a task direction at a body point with chosen joints locked, for ``sim.query``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.rigid.core.dynamics_query.host import dynamics_query


def run(sim, body_ids, points, direction, dof_mask=None, *, env_ids=None, device):
    """Mobility and effective mass of a unit load along ``direction`` at one body point per environment.

    ``body_ids`` ``[N]`` and world ``points`` ``[N, 3]`` select the point (as ``dynamics_query``),
    ``env_ids`` the ``N`` environments (all when None). ``direction`` is ``[3]`` or ``[N, 3]`` in
    world coordinates. ``dof_mask`` is ``[nv]`` or ``[N, nv]``, True for a free degree of freedom
    and False for a locked one; None leaves every degree of freedom free. The mass matrix and the
    point Jacobian are those of the current positions; the simulation is unchanged. Returns
    ``TaskEffectiveMass`` (unit direction, generalized and directional response, effective mass,
    reachable).
    """
    queried = dynamics_query(sim, body_ids, points, env_ids=env_ids)
    count, width = queried.mass.shape[:2]
    dtype = queried.mass.dtype
    direction = np.array(np.broadcast_to(np.asarray(direction, dtype), (count, 3)))
    if dof_mask is None:
        mask = np.ones((count, width), np.bool_)
    else:
        mask = np.asarray(dof_mask)
        if mask.dtype != np.bool_:
            raise TypeError('dof_mask must be boolean')
        mask = np.array(np.broadcast_to(mask, (count, width)))
    return ops.run('task_effective_mass', queried.mass, np.ascontiguousarray(queried.jacp), direction, mask,
                   device=device)
