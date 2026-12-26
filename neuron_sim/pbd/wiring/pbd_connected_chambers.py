"""Projects connected closed chambers that share isothermal gas toward their common volume after the PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device,
        reference_volume, coefficient, external_pressure, compliance, triangles, face_region, region_group,
        constraint_valid, iterations):
    """Run pbd_connected_chambers as one more constraint of the step just taken; returns position and velocity.

    The unit's kernel has no array entry: on a device it is built for the faces, regions and groups and
    launched port by port, with the region groups as per-environment rows and every face valid.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    if device == 'reference':
        result = ops.run('pbd_connected_chambers', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, reference_volume=reference_volume,
                         coefficient=coefficient, external_pressure=external_pressure, compliance=compliance,
                         triangles=triangles, face_region=face_region, region_group=region_group, valid=valid,
                         constraint_valid=constraint_valid, iterations=iterations, device=device)
        moved, speed = result.position, result.velocity
    else:
        count = len(position)
        region_group = np.asarray(region_group)
        kernel = ops.build('pbd_connected_chambers', (triangles, face_region, position.shape[1],
                                                      compliance.shape[1], int(iterations)))
        ports = dict(timestep=np.broadcast_to(step, (count, 3)), original_position=start, initial_velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, reference_volume=reference_volume,
                     coefficient=coefficient, external_pressure=external_pressure, compliance=compliance,
                     region_group=np.broadcast_to(region_group, (count, *region_group.shape)), valid=valid,
                     constraint_valid=constraint_valid, face_valid=np.ones((count, len(triangles)), bool))
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        outputs = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, speed = outputs['position'], outputs['velocity']
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, speed)}
