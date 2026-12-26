"""Regional second moments projected toward target tensors, run as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, guard, masses, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, fixed_mass,
        membership, frame, target, compliance, iterations):
    """Return the step state's position and velocity after ``pbd_inertia_shape`` continues the step.

    ``fixed_mass`` is the mass of the nodes the step holds fixed (zero inverse mass), which still weigh
    in the moments: a scalar, ``(nnode,)`` or ``(nenv, nnode)``. ``compliance`` None keeps the regions
    rigid. On a device the kernel is built for the sizes, timestep and rounds and launched port by port.
    An environment with a non-finite node position, velocity or inverse mass keeps its state for the step.
    """
    stepped, valid, clean = guard(enabled, valid, position=position, original_position=original_position,
                                  velocity=velocity, inv_mass=inv_mass)
    inv_mass = clean['inv_mass']
    if not stepped.any():
        return {'position': position, 'velocity': velocity}
    real = position.dtype if device == 'reference' else np.dtype(np.float32)
    step, start, carry, acceleration = continued(timestep, clean['position'], clean['original_position'])
    mass, fixed = masses(inv_mass, valid)
    membership = np.asarray(membership, bool)
    if compliance is not None:
        compliance = np.asarray(compliance, real)
    nodes = dict(position=start.astype(real), velocity=carry.astype(real), acceleration=acceleration.astype(real),
                 mass=np.where(fixed, fixed_mass, mass).astype(real), fixed=fixed, valid=valid,
                 frame=np.asarray(frame, real), target=np.asarray(target, real))
    if device == 'reference':
        result = ops.run('pbd_inertia_shape', timestep=step, membership=membership, compliance=compliance,
                         iterations=iterations, device=device, **nodes)
        moved, speed = result.position, result.velocity
    else:
        nenv, particles = mass.shape
        regions = len(membership)
        if compliance is None:
            compliance = np.zeros((nenv, regions, 6), real)
        kernel = ops.build('pbd_inertia_shape', particles, regions, step, iterations)
        result = ops.launch(kernel, device=device, membership=np.broadcast_to(membership, (nenv, regions, particles)),
                            compliance=compliance, **nodes)
        moved, speed = (result[name].reshape(position.shape) for name in ('projected_position', 'recovered_velocity'))
    return {'position': merge(stepped, position, moved), 'velocity': merge(stepped, velocity, speed)}
