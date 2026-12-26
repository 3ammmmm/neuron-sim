"""Keeps the signed gap between the centroids of two weighted node groups within limits after the PBD advance."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device,
        weights, direction, lower, upper, compliance, iterations):
    """Run pbd_region_gap as one more constraint of the step just taken; returns position and velocity."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_region_gap', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, weights=weights, direction=direction, lower=lower, upper=upper,
                     compliance=compliance, valid=valid, iterations=iterations, device=device)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
