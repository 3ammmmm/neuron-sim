"""Cartesian inputs and detached entry-to-exit SPH references."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.sph.core.step_sph.host import Config
from neuron_sim.sph.core import sph_step_state as step
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary
from neuron_sim.sph.core.sph_fluid_step.reference import sph_fluid_step
from neuron_sim.sph.core.sph_neighbor_cache.reference import NeighborCache, sph_neighbor_cache
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from neuron_sim.types import Data
from tests.sph.core.test_sph_step_state import SPECS, initial


@dataclass(frozen=True)
class Frame:
    turn: int
    entry: Data
    exit: Data


def _copy(data):
    return data.replace(**{spec.name: getattr(data, spec.name).copy() for spec in SPECS})


def replay(config, entry):
    """Replay a read_state snapshot as supplied, including its wall links, not old diagnostics."""
    step.check_layout(config, SPECS, entry)
    result = _copy(entry)
    for spec in SPECS:
        if spec.name in step.SCRATCH:
            getattr(result, spec.name).fill(spec.zero)
        elif spec.name in step.STATE and spec.name not in ('next_id', 'crossings'):
            getattr(result, spec.name)[~entry.valid] = spec.zero
    cache = NeighborCache(*(getattr(entry, 'cache_' + name) for name in NeighborCache._fields))
    keys = np.where(entry.cache_generation == result.generation, cache.particle_id, -1)
    search = sph_neighbor_cache(result.pos, result.mass, result.valid, result.particle_id,
                                entry.support, entry.skin, cache._replace(particle_id=keys))
    result.rebuild[:] = search['rebuild']
    result.cache_pair_valid[:] = search['pair_valid']
    for name, values in search['cache']._asdict().items():
        getattr(result, 'cache_' + name)[:] = values
    result.cache_generation[result.rebuild] = result.generation[result.rebuild]

    for radius in np.unique(entry.support):
        rows = entry.support == radius
        pos, vel, mass, valid = (getattr(result, name)[rows] for name in ('pos', 'vel', 'mass', 'valid'))
        rest, stiffness = result.material_params[rows, :, :2].transpose(2, 0, 1)
        applied = entry.external_force[rows]
        fluid = sph_fluid_step(pos, vel, mass, valid, config.origin, config.cell_size, radius,
                               config.capacity, rest, stiffness, config.viscosity, applied, entry.dt[rows],
                               eos='linear')
        if config.nboundary:
            active = valid & ~fluid['bad_mass']
            wall = sph_boundary(pos, vel, mass, fluid['density'], active, entry.boundary_pos[rows],
                                entry.boundary_mass[rows], entry.boundary_valid[rows], entry.wall_id[rows],
                                entry.wall_center[rows], entry.wall_vel[rows], entry.wall_omega[rows],
                                entry.boundary_pair[rows], entry.boundary_pair_valid[rows], radius,
                                rest, stiffness, config.viscosity)
            fluid.update(zip(step.BOUNDARY_OUTPUTS, wall, strict=True))
            applied = np.where(active[..., None], applied, 0) + wall[3] + wall[4]
            fluid['total_force'] = fluid['force'] + applied
            fluid['pos'], fluid['vel'], _ = sph_particle_step(
                pos, vel, mass, fluid['total_force'], 0, entry.dt[rows], valid)
        for name, values in fluid.items():
            getattr(result, step.FLUID_NAMES.get(name, name))[rows] = values
    return result


def scene(nenv=129, *, moving=True, dtype=np.float32):
    """Return (Config, enable snapshot). Adjacent environments mirror each other."""
    config = Config(3, 3, nboundary=1, nwall=1, nboundary_pair=3, cell_size=.25, viscosity=1 / 512)
    data = initial(config, nenv, dtype)
    sign = np.where(np.arange(nenv) % 2, -1, 1)
    data.dt[:] = .25
    data.skin[:] = .75
    data.pos[..., 0] = sign[:, None] * [0, 1.0625, 3]
    exchange = np.arange(nenv - 1)
    exchange = exchange[exchange % 4 >= 2]
    data.pos[exchange, 2, 0] = 2.03125 * sign[exchange]
    data.vel[:, 1, 0] = -.5 * sign
    data.mass[:] = [1, .875, 1.25]
    data.material_params[..., 1] = 1 / 32
    data.generation[:] = 2**40 + np.arange(3)
    data.material_id[:] = 2**44 + np.arange(3)
    data.temperature[:] = np.arange(nenv)[:, None] + [280, 300, 320]
    data.crossings[..., 2] = 2**35 + np.arange(3)
    data.external_force[-1, 1, 2] = .03125
    data.boundary_valid[:] = True
    data.boundary_mass[:] = .5
    data.wall_id[:] = 0
    data.boundary_pos[:, 0, 0] = 3 * sign
    data.boundary_pos[:, 0, 1] = .375 * sign
    data.wall_center[:] = data.boundary_pos
    data.wall_center[:, 0, 0] -= .25 * sign
    if moving:
        data.wall_vel[:, 0, 1] = sign
    _links(data)
    return config, data


def _links(data):
    delta = data.pos - data.boundary_pos
    inside = (delta * delta).sum(axis=-1) < data.support[:, None] ** 2
    data.boundary_pair_valid[:] = inside & data.valid & data.boundary_valid
    data.boundary_pair[:] = -1
    rows, slots = np.nonzero(data.boundary_pair_valid)
    data.boundary_pair[rows, slots, 0] = slots
    data.boundary_pair[rows, slots, 1] = 0


def updates(source, previous, turn):
    """Full-batch write kwargs for turns 1..5, based on this path's previous exit."""
    data = _copy(previous)
    shift = data.dt[:, None, None] * data.wall_vel
    data.boundary_pos[:] += shift
    data.wall_center[:] += shift
    if turn == 3:
        data.wall_vel[:] *= -1
    if turn in (2, 4):
        data.vel[:, 1, 0] *= -1
    if turn == 2:
        data.valid[-1, 2] = False
    if turn == 3:
        for name in step.STATE:
            if name != 'next_id':
                getattr(data, name)[-1, 2] = getattr(source, name)[-1, 2]
        data.particle_id[-1, 2] = data.next_id[-1]
        data.next_id[-1] += 1
        data.temperature[-1, 2] = 400
        for name in (*step.STATE, 'external_force'):
            if name != 'next_id':
                values = getattr(data, name)
                values[0, [0, 2]] = values[0, [2, 0]]
    if turn == 4:
        for name in (*step.STATE, *step.INPUT):
            if name != 'next_id':
                getattr(data, name)[-1] = getattr(source, name)[-1]
        data.generation[-1] += 2**32
        data.temperature[-1] += 17
    _links(data)
    return {name: getattr(data, name) for name in step.STATE + step.INPUT
            if not np.array_equal(getattr(previous, name), getattr(data, name))}


def frames(config, source):
    """Yield six independent snapshots; only reference exits feed subsequent entries."""
    entry = _copy(source)
    for turn in range(6):
        result = replay(config, entry)
        yield Frame(turn, entry, result)
        if turn < 5:
            entry = _copy(result).replace(**updates(source, result, turn + 1))
