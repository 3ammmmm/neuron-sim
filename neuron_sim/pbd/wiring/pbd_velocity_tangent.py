"""Projects edge length rates of the velocities the PBD step recovered, at its projected positions."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import guard, merge


def run(position, velocity, inv_mass, valid, enabled, device, endpoints, constraint_valid, length_rate, side,
        iterations):
    """Return the step state's velocity after ``pbd_velocity_tangent``; positions are not changed.

    Constants, as ``pbd_velocity_tangent`` takes them: ``endpoints`` ``(C, 2)`` node indices;
    ``constraint_valid`` ``(nenv, C)``; ``length_rate`` ``(nenv, C)``; ``side`` ``(nenv, C)`` integers
    (0 holds the rate, +1 limits it above, -1 below); ``iterations`` sweeps. Only the environments the
    advance stepped change; an environment with a non-finite node position, velocity or inverse mass
    keeps its velocity.
    """
    stepped, valid, nodes = guard(enabled, valid, position=position, velocity=velocity, inv_mass=inv_mass)
    if not stepped.any():
        return {'velocity': velocity}
    real = position.dtype if device == 'reference' else np.dtype(np.float32)
    result = ops.run('pbd_velocity_tangent', position=nodes['position'].astype(real),
                     velocity=nodes['velocity'].astype(real), inv_mass=nodes['inv_mass'].astype(real),
                     endpoints=np.asarray(endpoints), valid=valid, constraint_valid=np.asarray(constraint_valid, bool),
                     length_rate=np.asarray(length_rate, real), side=np.asarray(side), iterations=iterations,
                     device=device)
    return {'velocity': merge(stepped, velocity, result.velocity)}
