"""Alignment of material frames with target directions after the PBD advance, as one more constraint of the step.

On the simulator and the device the kernel has no array-level entry: it is built from the node groups
and launched port by port.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, guard, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, nodes, weights,
        target_frame, locked, constraint_valid, iterations):
    """Run ``pbd_frame_alignment`` on the step just taken; returns the PBD position and velocity.

    An environment with a non-finite node position, velocity or inverse mass keeps its state for the step.
    """
    stepped, valid, clean = guard(enabled, valid, position=position, original_position=original_position,
                                  velocity=velocity, inv_mass=inv_mass)
    inv_mass = clean['inv_mass']
    if not stepped.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, clean['position'], clean['original_position'])
    real = position.dtype
    weights, target_frame, nodes = np.asarray(weights, real), np.asarray(target_frame, real), np.asarray(nodes)
    locked, constraint_valid = np.asarray(locked, bool), np.asarray(constraint_valid, bool)
    if device == 'reference':
        result = ops.run('pbd_frame_alignment', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, nodes=nodes, weights=weights,
                         target_frame=target_frame, locked=locked, valid=valid, constraint_valid=constraint_valid,
                         iterations=iterations, device=device)
        moved, sped = result.position, result.velocity
    else:
        kernel = ops.build('pbd_frame_alignment', nodes, position.shape[1], iterations)
        ports = dict(timestep=np.full((len(position), 3), step, real), position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, weights=weights, target_frame=target_frame,
                     locked=locked, valid=valid, constraint_valid=constraint_valid)
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        tiles = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, sped = (tiles[name].reshape(position.shape) for name in ('position', 'velocity'))
    return {'position': merge(stepped, position, moved), 'velocity': merge(stepped, velocity, sped)}
