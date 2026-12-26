"""Mass-weighted shape matching of particle clusters, run as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, masses, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, fixed_mass,
        rest_position, membership, iterations):
    """Return the step state's position and velocity after ``pbd_shape_matching`` continues the step.

    ``fixed_mass`` is the mass of the nodes the step holds fixed (zero inverse mass), which still take
    part in the cluster fits: a scalar, ``(nnode,)`` or ``(nenv, nnode)``.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    real = position.dtype if device == 'reference' else np.dtype(np.float32)
    step, start, carry, acceleration = continued(timestep, position, original_position)
    mass, fixed = masses(inv_mass, valid)
    result = ops.run('pbd_shape_matching', timestep=step, position=start.astype(real), velocity=carry.astype(real),
                     acceleration=acceleration.astype(real), mass=np.where(fixed, fixed_mass, mass).astype(real),
                     rest_position=np.asarray(rest_position, real), membership=np.asarray(membership, bool),
                     fixed=fixed, valid=valid, iterations=iterations, device=device)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
