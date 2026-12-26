"""Twist limits between two mass-fitted regions, projected as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, guard, masses, merge


def _launch(device, step, fields, membership, iterations, angle, angle_valid):
    """The kernel of pbd_region_twist on the batch: it has no array-level device entry.

    The kernel is built for the shared membership and launched port by port; the per-environment
    twist data become one-row tiles and come back in the carried fields' shapes.
    """
    nenv = len(fields['position'])
    kernel = ops.build('pbd_region_twist', membership, int(iterations))
    ports = dict(fields, timestep=np.full((nenv, 3), step, np.float32), previous_angle=angle,
                 history_valid=angle_valid)
    names = kernel.reads if kernel.input_names is None else kernel.input_names
    out = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
    moved, speed = (out[name].reshape(fields['position'].shape) for name in ('position', 'velocity'))
    return moved, speed, out['angle'].reshape(angle.shape), out['history_valid'].reshape(angle_valid.shape) != 0


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, angle, angle_valid, device, *,
          fixed_mass, rest_position, membership, axis, lower, upper, compliance, iterations):
    """Run pbd_region_twist from the carried twist angle; returns position, velocity and the twist history.

    Dynamic nodes weigh ``1 / inv_mass`` in the region fits; fixed nodes weigh ``fixed_mass``
    (``(nenv, nnode)``), because the operator requires a positive mass on every valid node. On the
    reference device this is the operator's reference; on a device the operator's kernel is built
    for the membership and launched port by port. An environment with a non-finite node position, velocity
    or inverse mass keeps its state and twist history for the step.
    """
    stepped, valid, nodes = guard(enabled, valid, position=position, original_position=original_position,
                                  velocity=velocity, inv_mass=inv_mass)
    if not stepped.any():
        return {'position': position, 'velocity': velocity, 'angle': angle, 'angle_valid': angle_valid}
    step, start, carry, acceleration = continued(timestep, nodes['position'], nodes['original_position'])
    mass, fixed = masses(nodes['inv_mass'], valid)
    mass = np.where(fixed, np.asarray(fixed_mass, mass.dtype), mass)
    fields = dict(position=start, velocity=carry, acceleration=acceleration, mass=mass, rest_position=rest_position,
                  fixed=fixed, valid=valid, axis=axis, lower=lower, upper=upper, compliance=compliance)
    membership = np.asarray(membership, bool)
    if device == 'reference':
        result = ops.run('pbd_region_twist', timestep=step, membership=membership, previous_angle=angle,
                         history_valid=angle_valid, iterations=iterations, device=device, **fields)
        moved, speed, twist, history = result.position, result.velocity, result.angle, result.history_valid
    else:
        moved, speed, twist, history = _launch(device, step, fields, membership, iterations, angle, angle_valid)
    return {'position': merge(stepped, position, moved),
            'velocity': merge(stepped, velocity, speed),
            'angle': merge(stepped, angle, twist),
            'angle_valid': merge(stepped, angle_valid, history)}
