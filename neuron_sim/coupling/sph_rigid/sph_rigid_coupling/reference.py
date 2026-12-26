"""Two-way SPH boundary exchange and free rigid motion."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary
from neuron_sim.sph.core.sph_particle_step import sph_particle_step


def sph_rigid_coupling(
    pos, vel, mass, fluid_density, valid, boundary_local, boundary_mass, boundary_valid,
    body_id, xpos, xquat, velocity, omega, body_mass, inertia, pair, pair_valid,
    smoothing_length, reference_density, pressure_coefficient, viscosity, dt, *,
    fixed=False, kinematic=False,
):
    """Advance both sides once under boundary forces alone, in pos precision.

    Fluid (E,N) density excludes boundaries. Each valid sample (E,B) has a
    local body_id and a body-frame offset from its COM. Unit wxyz xquat maps
    body to world; inertia is body-frame. Body states (E,W) and all returned
    vectors are world-frame, with trailing 3. pair (E,P,2) indexes local
    particles and samples. Disabled slots may contain junk; repeats count.
    Invalid samples return zeros. Invalid or bad-mass particles are excluded
    and frozen. Fixed, massless and kinematic bodies report loads but retain
    their prescribed states. dt is positive, scalar or (E,).

    pos, vel, xpos, xquat, velocity and omega are exit states. Sample geometry,
    densities, pressures, forces and torques about entry COMs are entry fields.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    mass = np.asarray(mass, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    active = valid & np.isfinite(mass) & (mass > 0)
    xpos, xquat, velocity, omega, body_mass, inertia, local = (
        np.asarray(value, dtype=dtype)
        for value in (xpos, xquat, velocity, omega, body_mass, inertia, boundary_local)
    )
    body_id = np.asarray(body_id)
    enabled = np.asarray(boundary_valid, dtype=bool)
    if (local.ndim != 3 or local.shape[0] != len(pos) or local.shape[-1] != 3
            or enabled.shape != local.shape[:2] or body_id.shape != enabled.shape
            or body_id.dtype.kind not in 'iu'):
        raise ValueError('expected local offsets (E,B,3), validity and integer body_id (E,B)')
    if (xpos.ndim != 3 or xpos.shape[0] != len(pos) or xpos.shape[-1] != 3
            or velocity.shape != xpos.shape or omega.shape != xpos.shape
            or xquat.shape != xpos.shape[:2] + (4,)):
        raise ValueError('expected body vectors (E,W,3) and quaternions (E,W,4)')

    env, sample = np.nonzero(enabled)
    owner = body_id[env, sample]
    if np.any(owner < 0) or np.any(owner >= xpos.shape[1]):
        raise ValueError('body_id out of range')
    body = env, owner
    arm = (_math.quat_to_mat(xquat[body]) @ local[enabled, :, None])[..., 0]
    boundary_pos = np.zeros_like(local)
    boundary_vel = np.zeros_like(local)
    boundary_pos[enabled] = xpos[body] + arm
    boundary_vel[enabled] = velocity[body] + np.cross(omega[body], arm)

    sample_id = np.broadcast_to(np.arange(local.shape[1]), enabled.shape)
    increment, density, pressure, normal, drag, reaction, _ = sph_boundary(
        pos, vel, mass, fluid_density, active, boundary_pos, boundary_mass, enabled,
        sample_id, boundary_pos, boundary_vel, np.zeros_like(local), pair, pair_valid,
        smoothing_length, reference_density, pressure_coefficient, viscosity,
    )
    body_force = np.zeros_like(xpos)
    body_torque = np.zeros_like(xpos)
    np.add.at(body_force, body, reaction[enabled])
    np.add.at(body_torque, body, np.cross(arm, reaction[enabled]))
    force = normal + drag
    new_pos, new_vel, bad_mass = sph_particle_step(pos, vel, mass, force, 0, dt, valid)
    rigid = maximal_free_motion.run(xpos, xquat, velocity, omega, body_mass, inertia,
                                    body_force, body_torque, 0, dt, fixed, kinematic)
    return dict(boundary_pos=boundary_pos, boundary_vel=boundary_vel, boundary_density=increment,
                density=density, pressure=pressure, pressure_force=normal, viscosity_force=drag,
                force=force, reaction=reaction, body_force=body_force, body_torque=body_torque,
                pos=new_pos, vel=new_vel, bad_mass=bad_mass, xpos=rigid.xpos, xquat=rigid.xquat,
                velocity=rigid.velocity, omega=rigid.omega)
