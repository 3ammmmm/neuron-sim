"""Clamps edge lengths into their compression and stretch limits after the PBD advance (strain limiting)."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device,
        rest_length, compression, stretch, endpoints, constraint_valid, iterations):
    """Run pbd_strain_limit as one more constraint of the step just taken; returns position and velocity.

    The unit's kernel has no array entry: on a device it is built for the endpoints and launched
    port by port.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    if device == 'reference':
        result = ops.run('pbd_strain_limit', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, rest_length=rest_length,
                         compression=compression, stretch=stretch, endpoints=endpoints, valid=valid,
                         constraint_valid=constraint_valid, iterations=iterations, device=device)
        moved, speed = result.position, result.velocity
    else:
        kernel = ops.build('pbd_strain_limit', (position.shape[1], endpoints, iterations))
        ports = dict(timestep=np.broadcast_to(step, (len(position), 3)), position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, valid=valid, rest_length=rest_length,
                     compression=compression, stretch=stretch, constraint_valid=constraint_valid)
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        outputs = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, speed = outputs['projected_position'], outputs['recovered_velocity']
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, speed)}
