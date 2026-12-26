"""Joint SPH and rigid-body exchange on one entry snapshot."""

from collections import namedtuple

import numpy as np

from neuron_sim.coupling.sph_rigid.sph_rigid_exchange.static import BINDING
from neuron_sim.coupling.sph_rigid.sph_rigid_coupling.reference import sph_rigid_coupling

Exchange = namedtuple('Exchange', BINDING.writes)


def run(pos, vel, mass, fluid_density, valid, boundary_local, boundary_mass, boundary_valid,
        wall_id, wall_body_id, xpos, xquat, velocity, omega, body_mass, inertia, pair, pair_valid,
        smoothing_length, reference_density, pressure_coefficient, viscosity, dt, fixed=False, kinematic=False):
    """Resolve sample -> wall -> body afresh, then exchange and advance once.

    wall_id (E,B) indexes wall_body_id (E,W) within each environment. Each
    boundary_local is relative to its owner's COM in body coordinates, not
    to a wall origin. Only enabled samples need valid identities. Supply fresh
    local (particle, sample) pairs and fluid-only density at every entry.

    The coupling transports samples using entry wxyz poses and world speeds.
    Its particle and free-motion steps exclusively consume force and the
    body_force/body_torque wrench, respectively, over the same positive dt.
    Commit the six exit state fields, never reapply the reported entry loads.
    reaction is per sample; torque is about the entry COM in world axes.
    Prescribed bodies report loads without integrating. No fluid internal
    forces, external loads or neighborhood search are included here.
    """
    enabled = np.asarray(boundary_valid, dtype=bool)
    walls = np.asarray(wall_id)
    owners = np.asarray(wall_body_id)
    if (enabled.ndim != 2 or walls.shape != enabled.shape or owners.ndim != 2
            or len(owners) != len(enabled) or walls.dtype.kind not in 'iu' or owners.dtype.kind not in 'iu'):
        raise ValueError('expected integer wall_id (E,B) and wall_body_id (E,W)')
    env, sample = np.nonzero(enabled)
    wall = walls[env, sample]
    if np.any(wall < 0) or np.any(wall >= owners.shape[1]):
        raise ValueError('wall_id out of range')
    body_id = np.zeros_like(walls, dtype=owners.dtype)
    body_id[env, sample] = owners[env, wall]
    result = sph_rigid_coupling(
        pos, vel, mass, fluid_density, valid, boundary_local, boundary_mass, enabled, body_id,
        xpos, xquat, velocity, omega, body_mass, inertia, pair, pair_valid, smoothing_length,
        reference_density, pressure_coefficient, viscosity, dt, fixed=fixed, kinematic=kinematic,
    )
    return Exchange(**result)
