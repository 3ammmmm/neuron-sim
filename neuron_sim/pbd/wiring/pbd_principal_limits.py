"""Limits on the normal strains of tetrahedra projected after the PBD advance, as one more constraint of the step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, reference, lower, upper,
        compliance, tets, constraint_valid, iterations):
    """Run ``pbd_principal_limits`` on the step just taken; returns the PBD position and velocity."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    real = position.dtype
    result = ops.run('pbd_principal_limits', timestep=step, position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, reference=np.asarray(reference, real),
                     lower=np.asarray(lower, real), upper=np.asarray(upper, real),
                     compliance=np.asarray(compliance, real), tets=np.asarray(tets), valid=valid,
                     constraint_valid=np.asarray(constraint_valid, bool), iterations=iterations, device=device)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
