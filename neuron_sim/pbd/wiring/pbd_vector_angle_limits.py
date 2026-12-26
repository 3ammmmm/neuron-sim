"""Angle limits between directed node pairs projected after the PBD advance, as one more constraint of the step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, lower, upper, compliance,
        endpoints, constraint_valid, iterations):
    """Run ``pbd_vector_angle_limits`` on the step just taken; returns the PBD position and velocity."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    real = position.dtype
    result = ops.run('pbd_vector_angle_limits', timestep=step, position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, lower=np.asarray(lower, real),
                     upper=np.asarray(upper, real), compliance=np.asarray(compliance, real),
                     endpoints=np.asarray(endpoints), valid=valid, constraint_valid=np.asarray(constraint_valid, bool),
                     iterations=iterations, device=device)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
