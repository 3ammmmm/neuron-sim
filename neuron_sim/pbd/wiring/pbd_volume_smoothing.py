"""Smooths closed shells along their normals and restores each shell's volume after the PBD advance."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device,
        rest_volume, compliance, triangles, face_component, face_valid, iterations):
    """Run pbd_volume_smoothing as one more constraint of the step just taken; returns position and velocity."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_volume_smoothing', timestep=step, position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, rest_volume=rest_volume, compliance=compliance,
                     triangles=triangles, face_component=face_component, valid=valid, face_valid=face_valid,
                     iterations=iterations, device=device)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
