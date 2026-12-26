"""Holds the volume of an open shell closed by mean-vertex caps over its boundary rings after the PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device,
        rest_volume, compliance, triangles, rings, constraint_valid, iterations):
    """Run pbd_open_chamber as one more constraint of the step just taken; returns position and velocity.

    The unit's kernel has no array entry: on a device it is built for the node, face and ring sizes
    and launched port by port, with the triangles and the nonempty rings, joined, as per-environment
    integer rows.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    if device == 'reference':
        result = ops.run('pbd_open_chamber', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, rest_volume=rest_volume,
                         compliance=compliance, triangles=triangles, rings=rings, valid=valid,
                         constraint_valid=constraint_valid, iterations=iterations, device=device)
        moved, speed = result.position, result.velocity
    else:
        count = len(position)
        triangles = np.asarray(triangles)
        loops = [np.asarray(ring) for ring in rings if len(ring)]
        joined = np.concatenate(loops) if loops else np.zeros(1, np.int32)
        kernel = ops.build('pbd_open_chamber', position.shape[1], len(triangles),
                           tuple(len(loop) for loop in loops), int(iterations))
        ports = dict(timestep=np.full(count, step), position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, rest_volume=rest_volume, compliance=compliance,
                     triangles=np.broadcast_to(triangles, (count, *triangles.shape)),
                     rings=np.broadcast_to(joined, (count, joined.size)), valid=valid,
                     constraint_valid=constraint_valid)
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        outputs = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, speed = outputs['position'], outputs['velocity']
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, speed)}
