"""Joint between two fitted particle clusters (anchor and axis), as one more constraint of the PBD step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, guard, masses, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, fixed_mass,
        rest_position, membership, local_anchor, reference_direction, compliance, iterations):
    """Return the step state's position and velocity after ``pbd_cluster_joint`` continues the step.

    ``fixed_mass`` is the mass of the nodes the step holds fixed (zero inverse mass), which still take
    part in the cluster fits: a scalar, ``(nnode,)`` or ``(nenv, nnode)``. An environment with a non-finite
    node position, velocity or inverse mass keeps its state for the step.
    """
    stepped, valid, clean = guard(enabled, valid, position=position, original_position=original_position,
                                  velocity=velocity, inv_mass=inv_mass)
    inv_mass = clean['inv_mass']
    if not stepped.any():
        return {'position': position, 'velocity': velocity}
    real = position.dtype if device == 'reference' else np.dtype(np.float32)
    step, start, carry, acceleration = continued(timestep, clean['position'], clean['original_position'])
    mass, fixed = masses(inv_mass, valid)
    result = ops.run('pbd_cluster_joint', timestep=step, position=start.astype(real), velocity=carry.astype(real),
                     acceleration=acceleration.astype(real), mass=np.where(fixed, fixed_mass, mass).astype(real),
                     rest_position=np.asarray(rest_position, real), membership=np.asarray(membership, bool),
                     fixed=fixed, valid=valid, local_anchor=np.asarray(local_anchor, real),
                     reference_direction=np.asarray(reference_direction, real),
                     compliance=np.asarray(compliance, real), iterations=iterations, device=device)
    return {'position': merge(stepped, position, result.position),
            'velocity': merge(stepped, velocity, result.velocity)}
