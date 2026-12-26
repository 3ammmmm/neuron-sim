"""Particles tracking moving kinematic frames, projected as one more constraint of the PBD step just taken."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, previous_pose, current_pose,
          device, **constants):
    """Run pbd_goal_motion from the carried frame poses; returns position, velocity and the previous poses.

    The frames move from ``previous_pose`` to ``current_pose`` during the step; afterwards the
    previous poses of the stepped environments become ``current_pose``.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'previous_pose': previous_pose}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_goal_motion', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, valid=valid, previous_pose=previous_pose, current_pose=current_pose,
                     device=device, **constants)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity),
            'previous_pose': merge(enabled, previous_pose, current_pose)}
