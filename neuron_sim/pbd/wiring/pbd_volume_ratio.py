"""Holds target ratios between the volumes of pairs of tetrahedral regions after the PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device,
        target_ratio, compliance, endpoints, membership, constraint_valid, iterations):
    """Run pbd_volume_ratio as one more constraint of the step just taken; returns position and velocity.

    The unit's kernel has no array entry: on a device it is built for the timestep, the tetrahedra and
    the pairs and launched port by port.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    if device == 'reference':
        result = ops.run('pbd_volume_ratio', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, target_ratio=target_ratio,
                         compliance=compliance, endpoints=endpoints, membership=membership, valid=valid,
                         constraint_valid=constraint_valid, iterations=iterations, device=device)
        moved, speed = result.position, result.velocity
    else:
        kernel = ops.build('pbd_volume_ratio', (step, position.shape[1], np.asarray(endpoints),
                                                np.asarray(membership), int(iterations)))
        ports = dict(position=start, velocity=carry, acceleration=acceleration, inv_mass=inv_mass,
                     target_ratio=target_ratio, compliance=compliance, valid=valid,
                     constraint_valid=constraint_valid)
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        outputs = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, speed = outputs['position'], outputs['velocity']
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, speed)}
