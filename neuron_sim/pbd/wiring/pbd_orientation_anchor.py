"""Swing anchors on material triangle normals projected after the PBD advance, as one more constraint of the step.

On the simulator and the device the kernel has no array-level entry: it is built from the node groups
and launched port by port.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, nodes, weights,
        target_axis, compliance, constraint_valid, iterations):
    """Run ``pbd_orientation_anchor`` on the step just taken; returns the PBD position and velocity."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    real = position.dtype
    weights, target_axis = np.asarray(weights, real), np.asarray(target_axis, real)
    compliance, nodes = np.asarray(compliance, real), np.asarray(nodes)
    constraint_valid = np.asarray(constraint_valid, bool)
    if device == 'reference':
        result = ops.run('pbd_orientation_anchor', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, nodes=nodes, weights=weights,
                         target_axis=target_axis, compliance=compliance, valid=valid,
                         constraint_valid=constraint_valid, iterations=iterations, device=device)
        moved, sped = result.position, result.velocity
    else:
        kernel = ops.build('pbd_orientation_anchor', nodes, position.shape[1], iterations)
        ports = dict(timestep=np.full((len(position), 3), step, real), position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, weights=weights, target_axis=target_axis,
                     compliance=compliance, valid=valid, constraint_valid=constraint_valid)
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        tiles = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, sped = (tiles[name].reshape(position.shape) for name in ('position', 'velocity'))
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, sped)}
