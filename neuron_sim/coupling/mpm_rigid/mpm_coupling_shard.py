"""Same-model redistribution at a completed quadratic MPM/rigid step.

Each batch is one shard. All boundary slots have stable topology even when
disabled. Material labels describe ownership, not a particle's current cell.
Grid addresses and contact samples have no meaning on the destination.
"""

from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime import layout, plan
from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.core.mpm_fiber_batch import static as fiber
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Data

OPERATOR = Operator(
    name="mpm_coupling_shard",
    summary="Redistribute environments of a completed quadratic MPM and rigid step across same-model shards.",
    reference=(),
    kernel=(),
    static=(),
    host=("Shard", "Commit", "Recovery", "migrate_coupling"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class Shard:
    data: Data
    material_id: np.ndarray
    boundary_material_id: np.ndarray
    source_id: np.ndarray


@dataclass(frozen=True)
class Commit:
    """Rigid consumer acknowledgement, including enabled zero-load sources."""

    shard: Shard
    consumed_version: np.ndarray
    consumed_source_id: np.ndarray


@dataclass(frozen=True)
class Recovery(Commit):
    """Audit only, in target boundary order. Never feed this load to a solver."""

    consumed_reaction: np.ndarray


_PARTICLE = batch.STATE + tuple(name for name in batch.READ_ONLY if batch.AXES[name][0] == 'particle')
_BODY = ('fixed', 'body_mass', 'inertia', 'rigid_xpos', 'rigid_xquat', 'body_velocity', 'omega')
_ROW = ('dt', 'grid_origin', 'grid_spacing', 'particle_version', 'grid_version', 'response_version')
_TOPOLOGY = ('env_id', 'particle_id', 'particle_valid', 'boundary_id', 'boundary_body_id', 'rigid_id')


def _check(value, shape, dtype, name):
    if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
        raise ValueError(f'invalid {name} shape or dtype')


def _slots(ids, mask=None):
    slots = np.arange(ids.size) if mask is None else np.flatnonzero(mask)
    keys = ids[slots]
    if np.any(keys < 0) or np.unique(keys).size != keys.size:
        raise ValueError('invalid or duplicate identity')
    return dict(zip(keys, slots, strict=True))


def _index(model, shards):
    extension = mpm_rigid_ports.build(model)
    if len(plan.declarations(model)) != 1 or plan.declarations(model)[0].state != extension.state:
        raise ValueError('expected the local MPM rigid extension')
    rows = {}
    for shard in shards:
        data = shard.data
        if getattr(type(data), '_step_owner', None) is not plan.declarations(model):
            raise ValueError('wrong batch owner')
        kinds = {'real': data.dtype, 'int': np.int32, 'bool': np.bool_}
        for spec in extension.state:
            shape = (data.nenv, *layout.field_shapes(spec, model)[0])
            _check(getattr(data, spec.name), shape, kinds[spec.kind], spec.name)
        _check(shard.material_id, data.particle_id.shape, np.int32, 'material_id')
        for name in ('boundary_material_id', 'source_id'):
            _check(getattr(shard, name), data.boundary_id.shape, np.int32, name)
        for row, env in enumerate(data.env_id):
            if env < 0 or env in rows:
                raise ValueError('invalid or duplicate environment')
            particles = _slots(data.particle_id[row], data.particle_valid[row])
            bodies = _slots(data.rigid_id[row])
            boundaries = _slots(data.boundary_id[row])
            _slots(shard.source_id[row])
            if not set(data.boundary_body_id[row]) <= bodies.keys():
                raise ValueError('unknown rigid owner')
            if (np.any(shard.material_id[row, data.particle_valid[row]] < 0)
                    or np.any(shard.boundary_material_id[row] < 0)):
                raise ValueError('invalid material identity')
            rows[env] = shard, row, particles, bodies, boundaries
    return rows


def _unbound(data):
    if np.any(data.boundary_node != -1) or data.enabled.any() or any(
            getattr(data, name).any() for name in batch.SCRATCH):
        raise ValueError('residual grid address or scratch')


def _committed(commit):
    shard = commit.shard
    data = shard.data
    version = data.particle_version
    _check(commit.consumed_version, version.shape, np.int32, 'consumed_version')
    _check(commit.consumed_source_id, data.enabled.shape, np.int32, 'consumed_source_id')
    if (np.any(version < 0) or np.any(version == np.iinfo(np.int32).max)
            or any(not np.array_equal(version, stamp) for stamp in (
                data.grid_version, data.response_version, commit.consumed_version))):
        raise ValueError('incomplete exchange')
    if isinstance(commit, Recovery):
        _unbound(data)
        _check(commit.consumed_reaction, data.reaction.shape, data.dtype, 'consumed_reaction')
        used = commit.consumed_source_id != -1
        if (np.any(data.contact_version != -1) or np.any(used & (version[:, None] == 0))
                or np.any(commit.consumed_source_id[used] != shard.source_id[used])
                or commit.consumed_reaction[~used].any()):
            raise ValueError('invalid recovery record')
        return commit.consumed_reaction
    if not np.array_equal(version, data.contact_version):
        raise ValueError('incomplete exchange')
    if np.any(data.enabled & (version[:, None] == 0)) or not np.array_equal(
            commit.consumed_source_id, np.where(data.enabled, shard.source_id, -1)):
        raise ValueError('missing or repeated source acknowledgement')
    for row, enabled in enumerate(data.enabled):
        nodes = data.boundary_node[row, enabled]
        if np.any(nodes < 0) or np.any(nodes >= data.impulse.shape[1]) or np.unique(nodes).size != nodes.size:
            raise ValueError('invalid exchange nodes')
        if (not np.array_equal(data.reaction[row, enabled], -data.impulse[row, nodes])
                or data.reaction[row, ~enabled].any()):
            raise ValueError('inconsistent exchange reaction')
    return data.reaction


def _align(old, new):
    if old.keys() != new.keys():
        raise ValueError('changed shard topology')
    return np.asarray([old[key] for key in new], dtype=np.intp), np.asarray(list(new.values()), dtype=np.intp)


def _restore(target, sources, destinations, records):
    template = target.data
    _unbound(template)
    arrays = {name: np.zeros_like(value) for name, value in vars(template).items() if isinstance(value, np.ndarray)}
    for name in _TOPOLOGY:
        arrays[name][:] = getattr(template, name)
    arrays['boundary_node'].fill(-1)
    arrays['contact_version'].fill(-1)
    consumed = np.full_like(template.boundary_id, -1)
    reaction = np.zeros_like(template.reaction)
    state = tuple(name for name, spec in layout.table(None).items() if spec.stage == 'state' and name in arrays)
    particle_fields = _PARTICLE
    if 'group_id' in arrays:
        particle_fields += ('group_id', 'material_slot', *fiber.HISTORY)
        arrays['group_id'].fill(-1)
        arrays['material_slot'].fill(-1)
    for dst, env in enumerate(template.env_id):
        origin, src, particles, bodies, boundaries = sources[env]
        data = origin.data
        if type(data) is not type(template) or data.dtype != template.dtype:
            raise ValueError('incompatible batch layout')
        _, _, new_particles, new_bodies, new_boundaries = destinations[env]
        old_particle, particle = _align(particles, new_particles)
        old_body, body = _align(bodies, new_bodies)
        old_wall, wall = _align(boundaries, new_boundaries)
        if (not np.array_equal(origin.material_id[src, old_particle], target.material_id[dst, particle])
                or not np.array_equal(origin.boundary_material_id[src, old_wall],
                                      target.boundary_material_id[dst, wall])
                or not np.array_equal(data.boundary_body_id[src, old_wall], template.boundary_body_id[dst, wall])
                or not np.array_equal(origin.source_id[src, old_wall], target.source_id[dst, wall])):
            raise ValueError('changed material, owner or source binding')
        for name in _ROW + state:
            arrays[name][dst] = getattr(data, name)[src]
        for name in particle_fields:
            arrays[name][dst, particle] = getattr(data, name)[src, old_particle]
        for name in _BODY:
            arrays[name][dst, body] = getattr(data, name)[src, old_body]
        ids, loads = records[env]
        consumed[dst, wall] = ids[old_wall]
        reaction[dst, wall] = loads[old_wall]
    result = Shard(template.replace(**arrays), target.material_id.copy(), target.boundary_material_id.copy(),
                   target.source_id.copy())
    return Recovery(result, arrays['particle_version'].copy(), consumed, reaction)


def migrate_coupling(model, commits, targets):
    """Return independent recoveries in target batch order, or publish none.

    Target templates supply topology only. Use -1 for unbound boundary_node
    and zero scratch. Supply fresh contacts and contact_version =
    consumed_version + 1 before entering mpm_rigid_ports.run.
    """
    commits, targets = tuple(commits), tuple(targets)
    sources = _index(model, (commit.shard for commit in commits))
    destinations = _index(model, targets)
    if sources.keys() != destinations.keys():
        raise ValueError('changed environment set')
    records = {}
    for commit in commits:
        loads = _committed(commit)
        for row, env in enumerate(commit.shard.data.env_id):
            records[env] = commit.consumed_source_id[row], loads[row]
    return tuple(_restore(target, sources, destinations, records) for target in targets)
