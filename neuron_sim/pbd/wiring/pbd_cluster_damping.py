"""Rigid-mode-preserving damping of particle clusters, applied to the velocities the PBD step recovered."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import guard, masses, merge


def run(position, velocity, inv_mass, valid, enabled, device, fixed_mass, membership, damping):
    """Return the step state's velocity after ``pbd_cluster_damping`` removes a fraction of its nonrigid part.

    ``fixed_mass`` is the mass of the nodes the step holds fixed (zero inverse mass), which still take
    part in the cluster fits: a scalar, ``(nnode,)`` or ``(nenv, nnode)``. An environment with a non-finite
    node position, velocity or inverse mass keeps its velocity.
    """
    stepped, valid, nodes = guard(enabled, valid, position=position, velocity=velocity, inv_mass=inv_mass)
    if not stepped.any():
        return {'velocity': velocity}
    real = position.dtype if device == 'reference' else np.dtype(np.float32)
    mass, fixed = masses(nodes['inv_mass'], valid)
    result = ops.run('pbd_cluster_damping', position=nodes['position'].astype(real),
                     velocity=nodes['velocity'].astype(real),
                     mass=np.where(fixed, fixed_mass, mass).astype(real), membership=np.asarray(membership, bool),
                     fixed=fixed, valid=valid, damping=damping, device=device)
    return {'velocity': merge(stepped, velocity, result.velocity)}
