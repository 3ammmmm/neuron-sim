"""Joins arc-length samples of two polylines with compliant stitches after the PBD advance (seams)."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device,
        reference_position, curve_a, curve_b, coordinate, compliance, constraint_valid, iterations):
    """Run pbd_curve_stitch as one more constraint of the step just taken; returns position and velocity.

    The unit's kernel has no array entry: on a device it is built for the two curves and launched
    port by port.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    if device == 'reference':
        result = ops.run('pbd_curve_stitch', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, reference_position=reference_position,
                         curve_a=curve_a, curve_b=curve_b, coordinate=coordinate, compliance=compliance,
                         valid=valid, constraint_valid=constraint_valid, iterations=iterations, device=device)
        moved, speed = result.position, result.velocity
    else:
        kernel = ops.build('pbd_curve_stitch',
                           (position.shape[1], coordinate.shape[1], curve_a, curve_b, iterations, False))
        ports = dict(timestep=np.full(len(position), step), position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, valid=valid,
                     reference_position=reference_position, coordinate=coordinate, compliance=compliance,
                     constraint_valid=constraint_valid)
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        outputs = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, speed = outputs['position'], outputs['velocity']
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, speed)}
