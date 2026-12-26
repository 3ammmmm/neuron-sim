"""Winch-driven chains, projected as one more constraint of the PBD step just taken."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, available_length, reel_speed,
          device, **constants):
    """Run pbd_reel_chain from the carried deployed lengths; returns position, velocity and the new lengths."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'available_length': available_length}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_reel_chain', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, valid=valid, available_length=available_length, reel_speed=reel_speed,
                     device=device, **constants)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity),
            'available_length': merge(enabled, available_length, result.available_length)}
