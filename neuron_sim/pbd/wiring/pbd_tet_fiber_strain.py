"""Fiber stretch limits in tetrahedra projected after the PBD advance, as one more constraint of the step.

On the simulator and the device the kernel has no array-level entry: it is built from the rest frame,
the topology and the step size and launched port by port.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, reference, tets,
        directions, compression, extension, compliance, constraint_valid, iterations):
    """Run ``pbd_tet_fiber_strain`` on the step just taken; returns the PBD position and velocity."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    real = position.dtype
    reference, directions = np.asarray(reference, real), np.asarray(directions, real)
    compression, extension = np.asarray(compression, real), np.asarray(extension, real)
    compliance, tets = np.asarray(compliance, real), np.asarray(tets)
    constraint_valid = np.asarray(constraint_valid, bool)
    if device == 'reference':
        result = ops.run('pbd_tet_fiber_strain', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, reference=reference, tets=tets,
                         directions=directions, compression=compression, extension=extension, compliance=compliance,
                         valid=valid, constraint_valid=constraint_valid, iterations=iterations, device=device)
        moved, sped = result.position, result.velocity
    else:
        kernel = ops.build('pbd_tet_fiber_strain', step, reference, tets, directions, iterations)
        ports = dict(position=start, velocity=carry, acceleration=acceleration, inv_mass=inv_mass,
                     compression=compression, extension=extension, compliance=compliance, valid=valid,
                     constraint_valid=constraint_valid)
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        tiles = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, sped = (tiles[name].reshape(position.shape) for name in ('position', 'velocity'))
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, sped)}
