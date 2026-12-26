"""Binds the activation history, the control and current FEM positions to fem_active_fiber, one environment at a time.

ctrl is the control (env, element) the activation relaxes toward. The solver passes the term field fiber_ctrl
(it starts at the constant ctrl; users write it before a step). Elements that are not valid are disabled; the
fiber's nodal force is added to the external load.
"""

import numpy as np

from neuron_sim import ops


def run(external_force, reference, tets, position, activation, dt, fixed, valid, direction, stiffness, contraction,
        tau, ctrl, enabled, device):
    count, dtype = len(tets), position.dtype
    reference = np.asarray(reference, dtype)
    direction = np.broadcast_to(np.asarray(direction, dtype), (count, 3))
    stiffness, contraction, tau = (np.broadcast_to(np.asarray(value, dtype), (count,))
                                   for value in (stiffness, contraction, tau))
    ctrl = np.broadcast_to(np.asarray(ctrl, dtype), activation.shape)
    enabled = np.broadcast_to(enabled, activation.shape) & valid
    updated, force = activation.copy(), external_force.copy()
    for env in range(len(position)):
        row = slice(env, env + 1)
        fiber = ops.run('fem_active_fiber', reference, tets, position[row], direction, stiffness, contraction, tau,
                        np.ascontiguousarray(ctrl[row]), activation[row], dt[env, 0], fixed=fixed[row],
                        enabled=enabled[row], device=device)
        updated[row] = fiber.activation
        force[row] += fiber.nodal_force
    return {'activation': updated, 'external_force': force}
