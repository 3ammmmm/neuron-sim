"""Chains threaded through moving rings, projected as one more constraint of the PBD step just taken."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, cursor, normal, device,
          **constants):
    """Run pbd_guide_ring from the carried crossing cursors; returns position, velocity and the new cursors."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'cursor': cursor}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_guide_ring', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, valid=valid, initial_segment=cursor, normal=normal, device=device,
                     **constants)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity),
            'cursor': merge(enabled, cursor, result.cursor)}
