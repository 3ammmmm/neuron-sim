"""Material points driven along paths on a deforming mesh, projected as one more constraint of the PBD step."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, time, target, target_velocity,
          device, **constants):
    """Run pbd_material_anchor_path at the carried path times and targets; returns position and velocity."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_material_anchor_path', timestep=step, position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, valid=valid, time=time, target=target,
                     target_velocity=target_velocity, device=device, **constants)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
