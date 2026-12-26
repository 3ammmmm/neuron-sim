"""Pulls the mass-weighted centroids of node regions toward their targets after the PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, masses, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device,
        membership, target, compliance, fixed_mass, iterations):
    """Run pbd_region_centroid as one more constraint of the step just taken; returns position and velocity.

    Dynamic nodes weigh ``1 / inv_mass``; fixed nodes, which the operator counts in the centroid but
    never moves, weigh ``fixed_mass`` (``(nenv, nnode)`` or broadcastable). The unit's kernel has no
    array entry: on a device it is built for the node and region counts and launched port by port.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    mass, fixed = masses(inv_mass, valid)
    mass = np.where(fixed, fixed_mass, mass).astype(mass.dtype, copy=False)
    if device == 'reference':
        result = ops.run('pbd_region_centroid', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, mass=mass, membership=membership, target=target,
                         compliance=compliance, fixed=fixed, valid=valid, iterations=iterations, device=device)
        moved, speed = result.position, result.velocity
    else:
        count, nodes = position.shape[:2]
        membership = np.asarray(membership)
        kernel = ops.build('pbd_region_centroid', (nodes, len(membership), int(iterations)))
        ports = dict(timestep=np.broadcast_to(step, (count, 3)), position=start, velocity=carry,
                     acceleration=acceleration, mass=mass,
                     membership=np.broadcast_to(membership, (count, *membership.shape)),
                     target=target, compliance=compliance, fixed=fixed, valid=valid)
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        outputs = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, speed = outputs['position'], outputs['velocity']
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, speed)}
