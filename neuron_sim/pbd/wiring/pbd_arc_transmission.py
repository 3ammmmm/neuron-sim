"""Holds weighted sums of polyline arc lengths at their targets after the PBD advance (belts, cable gearing)."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, **constants):
    """Run pbd_arc_transmission as one more constraint of the step just taken; returns position and velocity."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_arc_transmission', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, valid=valid, device=device, **constants)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
