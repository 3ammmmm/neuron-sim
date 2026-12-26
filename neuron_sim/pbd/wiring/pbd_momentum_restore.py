"""Restores total linear and angular momentum targets after the PBD step by a minimal rigid velocity change."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import guard, masses, merge


def run(position, velocity, inv_mass, valid, enabled, device, target_linear, target_angular):
    """Return the step state's velocity after ``pbd_momentum_restore``; positions are not changed.

    Node masses are ``1 / inv_mass``; nodes the step holds fixed (zero inverse mass) have zero mass,
    so they neither carry momentum nor move the center of mass. Constants: ``target_linear`` and
    ``target_angular`` ``(nenv, 3)``, the momentum to restore, angular about the new center of mass.
    Only the environments the advance stepped change; an environment with a non-finite node position,
    velocity or inverse mass keeps its velocity.
    """
    stepped, valid, nodes = guard(enabled, valid, position=position, velocity=velocity, inv_mass=inv_mass)
    if not stepped.any():
        return {'velocity': velocity}
    real = position.dtype if device == 'reference' else np.dtype(np.float32)
    mass, fixed = masses(nodes['inv_mass'], valid)
    result = ops.run('pbd_momentum_restore', position=nodes['position'].astype(real),
                     velocity=nodes['velocity'].astype(real),
                     mass=mass.astype(real), target_linear=np.asarray(target_linear, real),
                     target_angular=np.asarray(target_angular, real), fixed=fixed, valid=valid, device=device)
    return {'velocity': merge(stepped, velocity, result.velocity)}
