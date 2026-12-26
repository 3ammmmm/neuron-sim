"""Independent small, dense SPH-rigid exchange trajectories for live particles and free bodies."""

from dataclasses import dataclass

import mujoco
import numpy as np

STATE = ('pos', 'vel', 'xpos', 'xquat', 'velocity', 'omega')


@dataclass(frozen=True)
class Segment:
    """Caller loads applied as entry kicks, not extra arguments to the SPH-rigid exchange."""

    dt: np.ndarray
    fluid_force: np.ndarray
    body_force: np.ndarray


@dataclass(frozen=True)
class Frame:
    start: np.ndarray
    end: np.ndarray
    entry: dict
    output: dict
    external_fluid: np.ndarray
    external_body: np.ndarray
    inside: np.ndarray
    pair_impulse: np.ndarray
    sample_impulse: np.ndarray
    sample_angular: np.ndarray
    body_impulse: np.ndarray
    body_angular: np.ndarray
    world_inertia: np.ndarray


def _rotation(quat):
    matrix = np.empty((*quat.shape[:-1], 3, 3))
    for index in np.ndindex(quat.shape[:-1]):
        mujoco.mju_quat2Mat(matrix[index].reshape(9), quat[index])
    return matrix


def _advance(quat, spin, dt):
    result = np.empty_like(quat)
    for env, body in np.ndindex(quat.shape[:-1]):
        delta = np.array([1., 0., 0., 0.])
        mujoco.mju_quatIntegrate(delta, spin[env, body], dt[env])
        mujoco.mju_mulQuat(result[env, body], delta, quat[env, body])
        mujoco.mju_normalize4(result[env, body])
    return result


def reference_step(before, segment, start=0.):
    """Replay one pre-kick snapshot in double precision; pair axes are (E,N,B)."""
    data = {key: value.astype(float) if isinstance(value, np.ndarray) and value.dtype.kind == 'f' else value
            for key, value in before.items()}
    mass, body_mass = data['mass'], data['body_mass']
    if (not data['valid'].all() or not data['boundary_valid'].all() or not np.all(mass > 0)
            or not np.all(body_mass > 0) or np.any(data.get('fixed', False)) or np.any(data.get('kinematic', False))):
        raise ValueError('expected live samples, positive masses and free bodies')
    dt = np.broadcast_to(np.asarray(segment.dt, float), (len(mass),))
    if not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError('expected positive finite intervals')
    start = np.broadcast_to(start, dt.shape)
    step = dt[:, None, None]
    external_fluid = segment.fluid_force * step
    external_body = segment.body_force * step
    data.update(dt=dt, vel=data['vel'] + external_fluid / mass[..., None],
                velocity=data['velocity'] + external_body / body_mass[..., None])

    rotation = _rotation(data['xquat'])
    owner = np.take_along_axis(data['wall_body_id'], data['wall_id'], axis=1)
    body = np.arange(len(mass))[:, None], owner
    arm = np.einsum('ebij,ebj->ebi', rotation[body], data['boundary_local'])
    point = data['xpos'][body] + arm
    speed = data['velocity'][body] + np.cross(data['omega'][body], arm)
    offset = data['pos'][:, :, None] - point[:, None]
    distance = np.linalg.norm(offset, axis=-1)
    radius = data['smoothing_length']
    count = np.zeros(distance.shape, dtype=int)
    env, slot = np.nonzero(data['pair_valid'])
    particle, sample = data['pair'][env, slot].T
    np.add.at(count, (env, particle, sample), 1)
    inside = (count > 0) & (distance < radius)
    weight = count * data['boundary_mass'][:, None] * inside
    kernel = 315 / (64 * np.pi * radius**9)
    gap = radius**2 - distance**2
    increment = (weight * kernel * gap**3).sum(axis=2)
    density = data['fluid_density'] + increment
    pressure = data['pressure_coefficient'] * (density - data['reference_density'])
    scale = weight * (mass / density**2)[..., None]
    normal = (12 * kernel * scale * pressure[..., None] * gap**2)[..., None] * offset
    slip = speed[:, None] - data['vel'][:, :, None]
    drag = (45 * data['viscosity'] / (np.pi * radius**6) * scale * (radius - distance))[..., None] * slip
    pair_force = normal + drag
    force = pair_force.sum(axis=2)
    reaction = -pair_force.sum(axis=1)
    torque = np.cross(arm, reaction)
    membership = owner[:, :, None] == np.arange(data['xpos'].shape[1])

    def reduce_samples(values):
        return np.einsum('ebw,ebj->ewj', membership, values)

    pair_impulse = pair_force * step[..., None]
    sample_impulse = -pair_impulse.sum(axis=1)
    sample_angular = np.cross(arm, sample_impulse)
    linear, angular = reduce_samples(sample_impulse), reduce_samples(sample_angular)
    world = rotation @ data['inertia'] @ rotation.swapaxes(-1, -2)
    omega = data['omega']
    gyro = np.cross(omega, (world @ omega[..., None])[..., 0])
    spin = omega + np.linalg.solve(world, (angular - step * gyro)[..., None])[..., 0]
    velocity = data['velocity'] + linear / body_mass[..., None]
    vel = data['vel'] + pair_impulse.sum(axis=2) / mass[..., None]
    output = dict(boundary_pos=point, boundary_vel=speed, boundary_density=increment, density=density,
                  pressure=pressure, pressure_force=normal.sum(axis=2), viscosity_force=drag.sum(axis=2),
                  force=force, reaction=reaction, body_force=reduce_samples(reaction),
                  body_torque=reduce_samples(torque),
                  bad_mass=np.zeros_like(mass, bool), pos=data['pos'] + step * vel, vel=vel,
                  xpos=data['xpos'] + step * velocity, velocity=velocity, omega=spin,
                  xquat=_advance(data['xquat'], spin, dt))
    return Frame(start, start + dt, data, output, external_fluid, external_body, inside, pair_impulse,
                 sample_impulse, sample_angular, linear, angular, world)


def sph_exchange_reference(initial, schedule, start=0.):
    """Advance only reference exits. All candidate slots are re-filtered at each entry."""
    state = initial.copy()
    for segment in schedule:
        frame = reference_step(state, segment, start)
        yield frame
        state.update({name: frame.output[name] for name in STATE})
        start = frame.end
