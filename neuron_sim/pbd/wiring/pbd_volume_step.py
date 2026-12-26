"""Projects signed tetrahedron volumes toward their rest volumes after the PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device,
        endpoints, rest_volume, strength, constraint_valid, iterations):
    """Run pbd_volume_step as one more constraint of the step just taken; returns position and velocity.

    The operator's own ``valid`` is the per-element participation, given here as ``constraint_valid``
    ``(nenv, C)``. It treats every node as present, so the results are kept only on the valid nodes of
    the stepped environments. The unit's kernel has no array entry: on a device it is built for the
    tetrahedra and launched port by port.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    if device == 'reference':
        result = ops.run('pbd_volume_step', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, endpoints=endpoints, rest_volume=rest_volume,
                         strength=strength, valid=constraint_valid, iterations=iterations, device=device)
        moved, speed = result.position, result.velocity
    else:
        kernel = ops.build('pbd_volume_step', endpoints, position.shape[1], iterations)
        ports = dict(timestep=np.broadcast_to(step, (len(position), 3)), position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, rest_volume=rest_volume, strength=strength,
                     valid=constraint_valid)
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        outputs = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, speed = outputs['projected_position'], outputs['recovered_velocity']
    nodes = enabled[:, None] & valid
    return {'position': merge(nodes, position, moved), 'velocity': merge(nodes, velocity, speed)}
