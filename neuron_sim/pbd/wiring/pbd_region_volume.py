"""Holds signed volume budgets of tetrahedral regions after the PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device,
        rest_volume, compliance, endpoints, membership, constraint_valid, iterations):
    """Run pbd_region_volume as one more constraint of the step just taken; returns position and velocity.

    The unit's kernel has no array entry: on a device it is built for the tetrahedra and regions and
    launched port by port.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    if device == 'reference':
        result = ops.run('pbd_region_volume', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, rest_volume=rest_volume,
                         compliance=compliance, endpoints=endpoints, membership=membership, valid=valid,
                         constraint_valid=constraint_valid, iterations=iterations, device=device)
        moved, speed = result.position, result.velocity
    else:
        kernel = ops.build('pbd_region_volume', endpoints, membership, position.shape[1], iterations)
        ports = dict(timestep=np.broadcast_to(step, (len(position), 3)), position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, rest_volume=rest_volume, compliance=compliance,
                     valid=valid, constraint_valid=constraint_valid)
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        outputs = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, speed = outputs['position'], outputs['velocity']
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, speed)}
