"""Axial damping of the relative velocity along edges, applied to the velocities the PBD step recovered."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import merge


def run(position, velocity, inv_mass, valid, enabled, device, endpoints, constraint_valid, damping, iterations):
    """Return the step state's velocity after ``pbd_directional_damping``; positions are not changed.

    Constants, as ``pbd_directional_damping`` takes them: ``endpoints`` ``(C, 2)`` node indices;
    ``constraint_valid`` ``(nenv, C)``; ``damping`` a fraction in ``[0, 1]``, scalar or ``(nenv, C)``;
    ``iterations`` rounds. Only the environments the advance stepped change.
    """
    if not enabled.any():
        return {'velocity': velocity}
    real = position.dtype if device == 'reference' else np.dtype(np.float32)
    result = ops.run('pbd_directional_damping', position=position.astype(real), velocity=velocity.astype(real),
                     inv_mass=inv_mass.astype(real), endpoints=np.asarray(endpoints), valid=valid,
                     constraint_valid=np.asarray(constraint_valid, bool), damping=np.asarray(damping, real),
                     iterations=iterations, device=device)
    return {'velocity': merge(enabled, velocity, result.velocity)}
