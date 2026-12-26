"""Semi-implicit Euler step for SPH particles."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_particle_step",
    summary="Semi-implicit Euler step for SPH particles with a bad-mass mask.",
    reference=("sph_particle_step",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)


def sph_particle_step(pos, vel, mass, force, external_acc, dt, valid):
    """Return new position, velocity and a boolean bad-mass mask.

    pos, vel and net force have shape (E, N, 3); mass and valid
    have shape (E, N). Only force needs conversion to acceleration.
    external_acc is shared (3,), per environment (E, 3) or per particle
    (E, N, 3). dt is scalar or (E,). Arithmetic uses pos precision.
    Flag valid particles with nonpositive or nonfinite mass even at dt=0.
    Flagged, disabled and zero-step particles retain both input states.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    vel = np.asarray(vel, dtype=pos.dtype)
    force = np.asarray(force, dtype=pos.dtype)
    mass = np.asarray(mass, dtype=pos.dtype)
    valid = np.asarray(valid, dtype=bool)
    if vel.shape != pos.shape or force.shape != pos.shape:
        raise ValueError('vel and force must match pos')
    if mass.shape != pos.shape[:2] or valid.shape != mass.shape:
        raise ValueError('expected mass and valid (env, particle)')

    external_acc = np.asarray(external_acc, dtype=pos.dtype)
    if external_acc.shape == (len(pos), 3):
        external_acc = external_acc[:, None, :]
    external_acc = np.broadcast_to(external_acc, pos.shape)
    dt = np.broadcast_to(np.asarray(dt, dtype=pos.dtype), (len(pos),))

    bad_mass = valid & ((mass <= 0) | ~np.isfinite(mass))
    env, particle = np.nonzero(valid & ~bad_mass & (dt[:, None] != 0))
    index = (env, particle)
    step = dt[env, None]
    acc = force[index] / mass[index][:, None] + external_acc[index]
    new_vel = vel.copy()
    new_pos = pos.copy()
    new_vel[index] += step * acc
    new_pos[index] += step * new_vel[index]
    return new_pos, new_vel, bad_mass
