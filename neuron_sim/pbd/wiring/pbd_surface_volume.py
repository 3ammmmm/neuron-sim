"""Holds the enclosed volume of closed triangle shells after the PBD advance."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device,
        rest_volume, compliance, triangles, face_component, constraint_valid, iterations):
    """Run pbd_surface_volume as one more constraint of the step just taken; returns position and velocity."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_surface_volume', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, rest_volume=rest_volume, compliance=compliance, triangles=triangles,
                     face_component=face_component, valid=valid, constraint_valid=constraint_valid,
                     iterations=iterations, device=device)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
