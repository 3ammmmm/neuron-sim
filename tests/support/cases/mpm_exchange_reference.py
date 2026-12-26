"""Closed-support quadratic PIC exchange, with prescribed supports and spherical bodies."""

from dataclasses import dataclass, fields

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import reference as exchange
from neuron_sim.types import Data


@dataclass(frozen=True)
class Interval:
    start: np.ndarray
    stop: np.ndarray
    env_id: np.ndarray
    particle_id: np.ndarray
    entry: Data
    grid: Data
    response: Data
    committed: Data

    @property
    def post_momentum(self):
        return self.response.grid_mass[..., None] * self.response.grid_velocity

    @property
    def external(self):
        """Impulse on particles + moving bodies, excluding the supports themselves."""
        return -np.where(self.entry.fixed[..., None], self.response.body_impulse, 0).sum(axis=1)


def _ports(plan, data, env_id, particle_id):
    return dict(env_id=env_id, particle_id=particle_id,
                **{name: getattr(data, name) for name in plan.shapes if name not in state.IDENTITY})


def _snapshot(data):
    return data.replace(**{field.name: value.copy() for field in fields(data)
                           if isinstance(value := getattr(data, field.name), np.ndarray)})


def capture(model, data, env_id, particle_id, start, previous=None):
    """Record one exchange interval. Supply cleared MPM step-state scratch and stable IDs at entry."""
    plan = state.build(model, data.nenv, data.dtype)
    incoming = _ports(plan, data, env_id, particle_id)
    start = np.broadcast_to(start, (data.nenv,)).astype(float)
    if previous is None:
        plan.validate(incoming, plan.axes)
    else:
        old = _ports(plan, previous.committed, previous.env_id, previous.particle_id)
        plan.validate_exchange(old, incoming, plan.axes)
        assert_array_equal(env_id, previous.env_id)
        assert_array_equal(start, previous.stop)
        for name in ('particle_version', 'rigid_id', 'body_velocity', 'omega', 'rigid_xpos', 'rigid_xquat'):
            assert_array_equal(getattr(data, name), getattr(previous.committed, name), err_msg=name)
    entry = _snapshot(data)
    grid = exchange.rebuild(model, data)
    rebuilt = _snapshot(grid)
    response = exchange.run(model, grid)
    exchanged = _snapshot(response)
    committed = exchange.gather(model, response)
    plan.validate(_ports(plan, committed, env_id, particle_id), plan.axes)
    return Interval(start, start + entry.dt, env_id.copy(), particle_id.copy(), entry, rebuilt, exchanged, committed)


def _deposit(data, shape):
    coords = np.indices(shape).reshape(3, -1).T
    nodes = data.grid_origin[:, None] + coords * data.grid_spacing[:, None]
    distance = abs(data.particle_position[:, :, None].astype(float) - nodes[:, None]) / data.grid_spacing[:, None, None]
    basis = np.where(distance < .5, .75 - distance**2, .5 * np.maximum(1.5 - distance, 0)**2)
    active = data.particle_valid & (data.particle_mass > 0)
    weights = basis.prod(axis=-1) * active[..., None]
    shares = weights * data.particle_mass[..., None]
    mass = shares.sum(axis=1)
    momentum = shares.swapaxes(1, 2) @ data.particle_velocity
    return nodes, weights, mass, momentum


def _contact(data, nodes, mass, momentum):
    free = np.divide(momentum, mass[..., None], out=np.zeros_like(momentum), where=mass[..., None] > 0)
    corrected = free.copy()
    wall = np.zeros_like(data.point, dtype=float)
    reaction = np.zeros_like(wall)
    linear = np.zeros_like(data.body_velocity, dtype=float)
    angular = np.zeros_like(linear)
    for env, slot in zip(*np.nonzero(data.enabled), strict=True):
        node = data.boundary_node[env, slot]
        body, = np.flatnonzero(data.rigid_id[env] == data.boundary_body_id[env, slot])
        point = data.point[env, slot].astype(float)
        arm = point - data.rigid_xpos[env, body]
        wall[env, slot] = data.body_velocity[env, body] + np.cross(data.omega[env, body], arm)
        normal = data.normal[env, slot].astype(float)
        normal /= np.linalg.norm(normal)
        relative = free[env, node] - wall[env, slot]
        approach = -relative @ normal
        if not mass[env, node] or approach <= 0 or (nodes[env, node] - point) @ normal > data.distance[env, slot]:
            continue
        tangent = relative + approach * normal
        speed = np.linalg.norm(tangent)
        jump = approach * normal
        if speed:
            jump -= tangent * min(1., data.friction[env, slot] * approach / speed)
        corrected[env, node] += jump
        reaction[env, slot] = -mass[env, node] * jump
        linear[env, body] += reaction[env, slot]
        angular[env, body] += np.cross(arm, reaction[env, slot])
    return free, corrected, wall, reaction, linear, angular


def check_interval(frame, shape):
    """Replay from actual entry in double precision; return peak absolute error and bound fraction."""
    data, grid, response, end = frame.entry, frame.grid, frame.response, frame.committed
    peak = np.zeros(2)

    def compare(name, actual, expected, scale=None):
        error = abs(actual.astype(float) - expected)
        bound = 16 * np.finfo(data.dtype).eps * (1 + (abs(expected) if scale is None else scale))
        ratio = error / bound
        assert np.all(ratio <= 1), (name, np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())
        np.maximum(peak, [error.max(initial=0), ratio.max(initial=0)], out=peak)

    version = data.particle_version
    assert_array_equal(frame.stop, frame.start + data.dt)
    for stage, advanced in zip((data, grid, response, end), range(4), strict=True):
        assert_array_equal(stage.dt, data.dt)
        assert_array_equal(stage.contact_version, version + 1)
        for index, name in enumerate(('grid_version', 'response_version', 'particle_version')):
            assert_array_equal(getattr(stage, name), version + (index < advanced), err_msg=name)
        for name in ('boundary_id', 'boundary_node', 'boundary_body_id', 'enabled', 'rigid_id', 'fixed',
                     'point', 'normal', 'distance', 'friction', 'particle_mass', 'particle_valid'):
            assert_array_equal(getattr(stage, name), getattr(data, name), err_msg=name)

    nodes, weights, mass, momentum = _deposit(data, shape)
    active = data.particle_valid & (data.particle_mass > 0)
    compare('closed support', weights.sum(axis=2), active)
    compare('grid_position', grid.grid_position, nodes)
    compare('grid_mass', grid.grid_mass, mass)
    assert_array_equal(grid.grid_mass > 0, mass > 0)
    compare('grid_momentum', grid.grid_momentum, momentum)
    for name in ('grid_mass', 'grid_momentum'):
        assert_array_equal(getattr(response, name), getattr(grid, name), err_msg=name)
    free, corrected, wall, reaction, linear, angular = _contact(data, nodes, mass, momentum)
    post = mass[..., None] * corrected
    for name, expected in dict(free_velocity=free, grid_velocity=corrected, wall_velocity=wall,
                               impulse=post - momentum, reaction=reaction, body_impulse=linear,
                               angular_impulse=angular).items():
        actual = getattr(response, name)
        assert actual.dtype == data.dtype
        compare(name, actual, expected)
        assert_array_equal(actual, getattr(end, name), err_msg=name)
    compare('post_momentum', frame.post_momentum, post)
    assert_array_equal(response.reaction[~data.enabled], 0)
    unchanged = np.all(corrected == free, axis=-1)
    assert_array_equal(response.impulse[unchanged], 0)
    assert_array_equal(response.grid_velocity[unchanged], response.free_velocity[unchanged])
    fixed = data.fixed[..., None]
    inertia = data.inertia[..., :1, 0].astype(float)
    assert_array_equal(data.inertia, inertia[..., None] * np.eye(3))
    velocity = data.body_velocity + np.where(fixed, 0, linear / data.body_mass[..., None])
    spin = data.omega + np.where(fixed, 0, angular / inertia)
    step = data.dt[:, None, None].astype(float)
    compare('body_velocity', response.body_velocity, velocity)
    compare('omega', response.omega, spin)
    compare('rigid_xpos', response.rigid_xpos, data.rigid_xpos + np.where(fixed, 0, step * velocity))
    for name in ('body_velocity', 'omega', 'rigid_xpos', 'rigid_xquat'):
        actual = getattr(response, name)
        assert_array_equal(actual[data.fixed], getattr(data, name)[data.fixed], err_msg=name)
        assert_array_equal(getattr(end, name), actual, err_msg='second load: ' + name)

    recovered = weights @ corrected
    compare('particle_velocity_new', end.particle_velocity_new, recovered)
    compare('particle_velocity', end.particle_velocity, np.where(active[..., None], recovered, data.particle_velocity))
    compare('particle_position', end.particle_position, data.particle_position + step * recovered)
    external = -np.where(fixed, linear, 0).sum(axis=1)
    compare('external', frame.external, external)
    change = (frame.post_momentum.astype(float) - grid.grid_momentum).sum(axis=1)
    moving = np.where(fixed, 0, response.body_impulse).astype(float).sum(axis=1)
    scale = (abs(post) + abs(momentum)).sum(axis=1) + abs(linear).sum(axis=1)
    compare('grid + moving', change + moving, external, scale)
    world = angular + np.cross(data.rigid_xpos, linear)
    actual_world = response.angular_impulse.astype(float) + np.cross(data.rigid_xpos.astype(float),
                                                                    response.body_impulse)
    env, slot = np.nonzero(data.enabled)
    at_contact = np.zeros_like(reaction)
    at_contact[env, slot] = np.cross(data.point[env, slot].astype(float),
                                    response.impulse[env, data.boundary_node[env, slot]])
    moving_moment = np.where(fixed, 0, actual_world).sum(axis=1)
    external_moment = -np.where(fixed, world, 0).sum(axis=1)
    moment_scale = (abs(np.cross(data.point, reaction)).sum(axis=1) + abs(angular).sum(axis=1)
                    + abs(np.cross(data.rigid_xpos, linear)).sum(axis=1))
    compare('contact + moving moment', at_contact.sum(axis=1) + moving_moment, external_moment, moment_scale)
    returned = (end.particle_velocity.astype(float) - data.particle_velocity) * data.particle_mass[..., None]
    compare('PIC transfer', returned.sum(axis=1), change, scale)
    return peak
