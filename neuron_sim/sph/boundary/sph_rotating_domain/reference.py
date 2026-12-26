"""SPH pressure and finite transport in a moving frame per environment."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.sph.core.sph_pressure_step.reference import sph_pressure_step


def sph_rotating_domain(pos, vel, mass, valid, frame_pos, frame_quat, frame_vel, frame_acc,
                        omega, alpha, smoothing_length, reference_density, pressure_coefficient,
                        external_force, dt, *, eos):
    """Advance local offsets r and relative velocities dr/dt, both (E,N,3).

    frame_pos, frame_vel and frame_acc refer to the frame origin in world
    coordinates. Unit wxyz frame_quat maps local to world. omega and alpha
    are local angular velocity and its local time derivative. Frame inputs
    are shared vectors or one per environment. Over dt (scalar or E), use
    constant world origin acceleration and midpoint local angular velocity.
    external_force is in world newtons, broadcastable to (E,N,3).

    sph_pressure_step fields (including force and total_force) are current, local and
    exclude fictitious forces. The four inertial accelerations and their
    sum with real acceleration, relative_acc, are also current and local.
    Apply the real impulse semi-implicitly while transporting the frame
    over the full interval: differentiate R(r' + omega x r) in the frozen
    initial basis, then rotate the endpoint into the new basis. Integrate
    the origin's acceleration with the half-step position factor, not as
    a real impulse. pos, vel, world_pos, world_vel and frame state
    are at the end. Inactive slots keep local state and have zero world
    outputs. Feed pos, vel, frame_pos, frame_quat, frame_vel and omega back.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    nenv, nparticle = pos.shape[:2]
    vel = np.asarray(vel, dtype=pos.dtype)
    mass = np.asarray(mass, dtype=pos.dtype)
    valid = np.asarray(valid, dtype=bool)
    if vel.shape != pos.shape or mass.shape != pos.shape[:2] or valid.shape != mass.shape:
        raise ValueError('vel, mass and valid must match particle layout')

    def frame(value, width=3):
        return np.broadcast_to(np.asarray(value, dtype=pos.dtype), (nenv, width))

    origin, speed, acceleration = map(frame, (frame_pos, frame_vel, frame_acc))
    spin, angular_acc = map(frame, (omega, alpha))
    quat = frame(frame_quat, 4)
    if not np.isfinite(quat).all() or np.any(np.linalg.norm(quat, axis=-1) == 0):
        raise ValueError('expected finite nonzero frame_quat')
    quat = _math.normalize(quat)
    dt = np.broadcast_to(np.asarray(dt, dtype=pos.dtype), (nenv,))
    step = dt[:, None]
    next_origin = origin + step * (speed + 0.5 * step * acceleration)
    next_speed = speed + step * acceleration
    next_spin = spin + step * angular_acc
    identity = np.array([1, 0, 0, 0], dtype=pos.dtype)
    delta = _math.quat_integrate(identity, spin + 0.5 * step * angular_acc, dt)
    next_quat = _math.normalize(_math.quat_mul(quat, delta))

    active = (valid & np.isfinite(mass) & (mass > 0))[..., None]
    offset = np.where(active, pos, 0)
    relative = np.where(active, vel, 0)
    inverse = _math.quat_inv(quat)[:, None]
    applied = np.broadcast_to(np.asarray(external_force, dtype=pos.dtype), pos.shape)
    local_force = _math.rotate(np.where(active, applied, 0), inverse)
    candidates = np.broadcast_to(True, (nenv, nparticle, nparticle))
    result = sph_pressure_step(pos, vel, mass, candidates, smoothing_length, reference_density,
                               pressure_coefficient, local_force, 0, valid, eos=eos)
    real = result['total_force'] / np.where(active, mass[..., None], 1)
    rotation = np.cross(spin[:, None], offset)
    tangential = np.cross(spin[:, None], relative)
    translation = np.where(active, -_math.rotate(acceleration[:, None], inverse), 0)
    centrifugal = -np.cross(spin[:, None], rotation)
    coriolis = -2 * tangential
    euler = -np.cross(angular_acc[:, None], offset)
    relative_acc = real + translation + centrifugal + coriolis + euler

    drift = relative + rotation
    drift_acc = relative_acc + np.cross(angular_acc[:, None], offset) + tangential + np.cross(spin[:, None], drift)
    interval = step[:, None]
    end_drift = drift + interval * drift_acc
    end_offset = offset + interval * (end_drift - 0.5 * interval * translation)
    to_next = _math.quat_inv(delta)[:, None]
    next_pos = _math.rotate(end_offset, to_next)
    next_vel = _math.rotate(end_drift, to_next) - np.cross(next_spin[:, None], next_pos)
    moving = active & (interval != 0)
    next_pos = np.where(moving, next_pos, pos)
    next_vel = np.where(moving, next_vel, vel)
    world_pos = next_origin[:, None] + _math.rotate(np.where(active, next_pos, 0), next_quat[:, None])
    transport = np.where(active, next_vel, 0) + np.cross(next_spin[:, None], np.where(active, next_pos, 0))
    world_vel = next_speed[:, None] + _math.rotate(transport, next_quat[:, None])
    result.update(translation=translation, centrifugal=centrifugal, coriolis=coriolis, euler=euler,
                  relative_acc=relative_acc, pos=next_pos, vel=next_vel,
                  frame_pos=next_origin, frame_vel=next_speed, frame_quat=next_quat, omega=next_spin,
                  world_pos=np.where(active, world_pos, 0), world_vel=np.where(active, world_vel, 0))
    return result
