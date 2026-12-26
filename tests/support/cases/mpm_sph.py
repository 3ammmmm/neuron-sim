"""Float32 replay components, not a device runner or launch record."""

from functools import cache

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.coupling.exchange.coupling_point_motion import reference as coupling_point_motion
from neuron_sim.coupling.exchange.coupling_wrench_merge import reference as coupling_wrench_merge
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import reference as mpm
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import reference as sph
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from tests.support.cases.sph_cycle_reference import State, Wall, sph_cycle_reference
from tests.support.extension_case_runner import compare

DT = 1 / 16
MATERIAL = dict(smoothing_length=1, reference_density=1, pressure_coefficient=.5, viscosity=1 / 32, dt=DT)
SCHEDULE = ((True, True), (True, True), (True, False), (False, True), (False, False), (True, True))
BODY = ('xpos', 'xquat', 'velocity', 'omega')
STATE = (*BODY, 'particle_position', 'particle_velocity', 'pos', 'vel', 'version')
XML = '''<mujoco><custom>
  <numeric name="mpm_nparticle" data="1"/><numeric name="mpm_grid_shape" data="5 5 5"/>
  <numeric name="mpm_nneighbor" data="27"/><numeric name="mpm_nplane" data="1"/>
</custom></mujoco>'''


@cache
def _grid_model():
    return loader.put_model(mujoco.MjModel.from_xml_string(XML))


def initialize(nenv, seed=0):
    """One free COM per row in the local exchange layout; unit particle masses."""
    if nenv < 1:
        raise ValueError('empty batch')

    def batch(value):
        return np.broadcast_to(np.asarray(value, np.float32), (nenv, *np.shape(value))).copy()

    sign = np.where((np.arange(nenv) + seed) % 2, 1, -1).astype(np.float32)
    pos = batch([[2, 1.75, 2]] * 3)
    pos[..., 0] += sign[:, None] * [0.375, 1.3125, -.6875]
    vel = np.zeros_like(pos)
    vel[:, 1:, 0] = sign[:, None] * 2
    mass = batch([4]) + (np.arange(nenv) % 13)[:, None].astype(np.float32) / 8
    return dict(xpos=batch([[2, 2, 2]]), xquat=batch([[1, 0, 0, 0]]), velocity=batch([[.25, -.125, 0]]),
                omega=batch([[.125, 0, .5]]), body_mass=mass,
                inertia=batch([np.diag([2, 3, 4])]), particle_position=batch([[2.625, 1.9375, 2]]),
                particle_velocity=batch([[-3.5, 2, 0]]), pos=pos, vel=vel, version=np.zeros(nenv, np.int32))


def frame_inputs(state, index):
    """Combine the actual committed snapshot with this interval's link controls."""
    if not 0 <= index < len(SCHEDULE) or not np.all(state['version'] == index):
        raise ValueError('wrong entry version')
    shape = state['body_mass'].shape
    return dict(state, mpm_active=np.full(shape, SCHEDULE[index][0]), sph_active=np.full(shape, SCHEDULE[index][1]))


def _grid(entry, body, owner):
    model = _grid_model()
    data = mpm.create(model, len(owner), np.float32)
    local = np.array([0, .25, 0], np.float32)
    motion = coupling_point_motion.run(*body[:2], np.float32(0), *body[2:], owner, local, True, entry['mpm_active'])
    data.dt[:] = DT
    data.grid_spacing[:] = 1
    data.particle_valid[:] = True
    data.particle_mass[:] = 1
    data.boundary_node[:] = 62
    data.boundary_id[:] = data.boundary_body_id[:] = 0
    data.normal[:] = [1, 0, 0]
    data.distance[:] = .25
    version = entry['version']
    data = data.replace(particle_position=entry['particle_position'], particle_velocity=entry['particle_velocity'],
                        particle_version=version, grid_version=version, response_version=version,
                        contact_version=version + 1, enabled=entry['mpm_active'], point=motion.point_position,
                        rigid_xpos=body[0], rigid_xquat=body[1], body_velocity=body[2], omega=body[3],
                        body_mass=entry['body_mass'], inertia=entry['inertia'])
    return mpm.gather(model, mpm.run(model, mpm.rebuild(model, data)))


def _fluid(entry, body, owner):
    pos, vel = entry['pos'], entry['vel']
    ids = np.broadcast_to(np.arange(pos.shape[1]), pos.shape[:2])
    state = State(pos, vel, np.ones_like(ids, np.float32), ids >= 0, ids, np.zeros_like(pos, np.int64))
    fluid = next(sph_cycle_reference(state, 1, **MATERIAL))
    local = np.full_like(body[0], [0, -.25, 0])
    active = entry['sph_active']
    wall_mass = active.astype(np.float32)
    pairs = np.stack((ids, np.zeros_like(ids)), axis=-1).astype(np.int32)
    exchange = sph.run(pos, vel, state.mass, fluid.density, state.valid, local, wall_mass, active, owner, owner,
                       *body, entry['body_mass'], entry['inertia'], pairs, state.valid & active, **MATERIAL)
    wall = Wall(exchange.boundary_pos, wall_mass, exchange.boundary_vel)
    coupled = next(sph_cycle_reference(state, 1, wall=wall, **MATERIAL))
    moved, speed, _ = sph_particle_step(pos, vel, state.mass, coupled.force + exchange.force, 0, DT, state.valid)
    return exchange, dict(pos=moved, vel=speed, sph_neighbors=fluid.neighbors,
                          sph_wall_neighbors=coupled.wall_neighbors,
                          sph_density=exchange.density, sph_force=exchange.force, sph_internal=coupled.force,
                          sph_point=exchange.boundary_pos, sph_wall_velocity=exchange.boundary_vel,
                          sph_impulse=exchange.body_force * DT, sph_angular=exchange.body_torque * DT)


def reference(entry):
    """Return expected outputs and criteria for one actual entry, never measurements."""
    body = tuple(entry[name] for name in BODY)
    owner = np.zeros_like(entry['body_mass'], np.int32)
    grid = _grid(entry, body, owner)
    fluid, expected = _fluid(entry, body, owner)
    start = entry['version'].astype(np.float32) * DT
    sources = [coupling_wrench_merge.from_exchange(name, exchange, owner, owner, entry[name + '_active'],
                                                   start, start + DT)
               for name, exchange in (('mpm', grid), ('sph', fluid))]
    total = coupling_wrench_merge.run(body[0], grid.fixed, start, start + DT, sources)
    rigid = maximal_free_motion.run(*body, entry['body_mass'], entry['inertia'], total.body_force,
                                    total.body_torque, 0, DT)
    expected.update({name: getattr(rigid, name) for name in BODY})
    expected.update(version=grid.particle_version, particle_position=grid.particle_position,
                    particle_velocity=grid.particle_velocity, mpm_mass=grid.grid_mass, mpm_momentum=grid.grid_momentum,
                    mpm_grid_impulse=grid.impulse, mpm_point=grid.point, mpm_wall_velocity=grid.wall_velocity,
                    mpm_impulse=grid.body_impulse, mpm_angular=grid.angular_impulse, source_valid=total.source_valid,
                    body_impulse=total.body_impulse, angular_impulse=total.angular_impulse)
    rules = {name: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for name, value in expected.items()}
    for name, suffix in [('body_impulse', 'impulse'), ('angular_impulse', 'angular')]:
        rules[name] = dict(kind='sum', rounds=1, terms=[expected['mpm_' + suffix], expected['sph_' + suffix]])
    return expected, rules


def check_frame(entry, actual):
    """Check both sources and the single commit. Reports are numerical checks only."""
    expected, rules = reference(entry)
    checks = compare(actual, expected, rules, len(entry['version']))
    groups = {'mpm': {}, 'sph': {}, 'total': {}}
    for name, result in checks.items():
        group = 'total'
        if name.startswith(('mpm_', 'particle_')):
            group = 'mpm'
        elif name.startswith('sph_') or name in ('pos', 'vel'):
            group = 'sph'
        groups[group][name] = result
    for family in ('mpm', 'sph'):
        inactive = ~entry[family + '_active']
        response = 'grid_impulse' if family == 'mpm' else 'force'
        for suffix in ('impulse', 'angular', 'point', 'wall_velocity', response):
            name = family + '_' + suffix
            if np.any(actual[name][inactive[:, 0]] != 0):
                raise ValueError(f'{name}: inactive response')
    return groups


def check_sequence(initial, outputs):
    """Check one complete sequence of externally supplied readbacks, without claiming their origin."""
    state = initial
    reports = []
    for index, actual in zip(range(len(SCHEDULE)), outputs, strict=True):
        entry = frame_inputs(state, index)
        reports.append(check_frame(entry, actual))
        state = dict(state, **{name: actual[name] for name in STATE})
    return reports
