"""Frictional contact with translating planes projected after the PBD advance, as one more constraint of the step.

On the simulator and the device the kernel has no array-level entry: it is built from the slot order
and launched port by port.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, nodes, plane_point,
        normal, plane_velocity, compliance, friction, constraint_valid, iterations):
    """Run ``pbd_moving_boundary`` on the step just taken; returns the PBD position and velocity."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    real = position.dtype
    plane_point, normal = np.asarray(plane_point, real), np.asarray(normal, real)
    plane_velocity, compliance = np.asarray(plane_velocity, real), np.asarray(compliance, real)
    friction, nodes = np.asarray(friction, real), np.asarray(nodes)
    constraint_valid = np.asarray(constraint_valid, bool)
    if device == 'reference':
        result = ops.run('pbd_moving_boundary', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, nodes=nodes, plane_point=plane_point,
                         normal=normal, plane_velocity=plane_velocity, compliance=compliance, friction=friction,
                         valid=valid, constraint_valid=constraint_valid, iterations=iterations, device=device)
        moved, sped = result.position, result.velocity
    else:
        kernel = ops.build('pbd_moving_boundary', nodes, position.shape[1], iterations)
        ports = dict(timestep=np.full((len(position), 3), step, real), position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, valid=valid, plane_point=plane_point,
                     normal=normal, plane_velocity=plane_velocity, compliance=compliance, friction=friction,
                     constraint_valid=constraint_valid)
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        tiles = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, sped = (tiles[name].reshape(position.shape) for name in ('projected_position', 'recovered_velocity'))
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, sped)}
