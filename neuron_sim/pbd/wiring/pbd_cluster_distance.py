"""Unilateral distance limits between mass centers of particle clusters, as one more constraint of the PBD step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, masses, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, fixed_mass,
        membership, lower, upper, compliance, iterations):
    """Return the step state's position and velocity after ``pbd_cluster_distance`` continues the step.

    ``fixed_mass`` is the mass of the nodes the step holds fixed (zero inverse mass), which still weigh
    in the mass centers: a scalar, ``(nnode,)`` or ``(nenv, nnode)``. On a device the kernel is built
    for the sizes and launched port by port.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    real = position.dtype if device == 'reference' else np.dtype(np.float32)
    step, start, carry, acceleration = continued(timestep, position, original_position)
    mass, fixed = masses(inv_mass, valid)
    nodes = dict(position=start.astype(real), velocity=carry.astype(real), acceleration=acceleration.astype(real),
                 mass=np.where(fixed, fixed_mass, mass).astype(real), fixed=fixed, valid=valid,
                 lower=np.asarray(lower, real), upper=np.asarray(upper, real), compliance=np.asarray(compliance, real))
    membership = np.asarray(membership, bool)
    if device == 'reference':
        result = ops.run('pbd_cluster_distance', timestep=step, membership=membership, iterations=iterations,
                         device=device, **nodes)
        moved, speed = result.position, result.velocity
    else:
        nenv, particles = mass.shape
        count = nodes['lower'].shape[1]
        kernel = ops.build('pbd_cluster_distance', (particles, count, int(iterations)))
        result = ops.launch(kernel, device=device, timestep=np.full(nenv, step, real),
                            membership=np.broadcast_to(membership, (nenv, count, 2, particles)), **nodes)
        moved, speed = (result[name].reshape(position.shape) for name in ('position', 'velocity'))
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, speed)}
