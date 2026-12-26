"""Holds the total length of open or closed polylines after the PBD advance (inextensible cords)."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device,
        rest_length, compliance, chains, closed, constraint_valid, iterations):
    """Run pbd_curve_length as one more constraint of the step just taken; returns position and velocity.

    The unit's kernel has no array entry: on a device it is built for the chains and launched
    port by port.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    if device == 'reference':
        result = ops.run('pbd_curve_length', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, rest_length=rest_length,
                         compliance=compliance, chains=chains, closed=closed, valid=valid,
                         constraint_valid=constraint_valid, iterations=iterations, device=device)
        moved, speed = result.position, result.velocity
    else:
        kernel = ops.build('pbd_curve_length', chains, closed, position.shape[1], iterations)
        outputs = ops.launch(kernel, device=device, timestep=np.broadcast_to(step, (len(position), 3)),
                             original_position=start, initial_velocity=carry, acceleration=acceleration,
                             inv_mass=inv_mass, rest_length=rest_length, compliance=compliance, valid=valid,
                             constraint_valid=constraint_valid)
        moved, speed = outputs['position'], outputs['velocity']
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, speed)}
