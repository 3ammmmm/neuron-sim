"""Rigid fit of cluster material points to targets, then compliant tracking, as one more constraint of the PBD step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, guard, masses, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, fixed_mass,
        membership, barycentric, target, weights, compliance, target_valid, iterations):
    """Return the step state's position and velocity after ``pbd_cluster_targets`` continues the step.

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
    result = ops.run('pbd_cluster_targets', timestep=step, position=start.astype(real), velocity=carry.astype(real),
                     acceleration=acceleration.astype(real), mass=np.where(fixed, fixed_mass, mass).astype(real),
                     membership=np.asarray(membership, bool), barycentric=np.asarray(barycentric, real),
                     target=np.asarray(target, real), weights=np.asarray(weights, real),
                     compliance=np.asarray(compliance, real), fixed=fixed, valid=valid,
                     target_valid=np.asarray(target_valid, bool), iterations=iterations, device=device)
    return {'position': merge(stepped, position, result.position),
            'velocity': merge(stepped, velocity, result.velocity)}
