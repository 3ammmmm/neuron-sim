"""Frame-local reaction views. Contributors describe provenance, not extra loads."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.coupling.sph_rigid.sph_rigid_ports import bind_sph_rigid_ports
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import static as mpm_rigid_exchange
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import static as sph_rigid_exchange

OPERATOR = Operator(
    name="fluid_reaction_sources",
    summary="Bind the contributing particles of each SPH or MPM rigid-body reaction slot by stable identity.",
    reference=(),
    kernel=(),
    static=(),
    host=("Contributor", "Source", "ReactionSources", "bind_sph_sources", "bind_mpm_sources"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class Contributor:
    particle_id: int
    particle: int
    link: int
    generation: int | None = None


@dataclass(frozen=True)
class Source:
    source_id: tuple[str, int, int]
    body_id: int
    body: int
    wall: int | None
    node: int | None
    contributors: tuple[Contributor, ...]


@dataclass(frozen=True)
class ReactionSources:
    """Read output[env, slot] once for each non-None entry in slots.

    source_id is (family, stable environment, stable boundary). Body and
    particle slots are local to this producer. No per-body totals are inputs.
    """

    motion_version: int
    env_id: tuple[int, ...]
    grid_version: tuple[int, ...] | None
    output: tuple[str, str]
    point: str
    quantity: str
    slots: tuple[tuple[Source | None, ...], ...]

    def check(self, proposed):
        if self != proposed:
            raise ValueError('stale or inconsistent reaction sources')


def _field(name, value, shape, kinds='iu'):
    array = np.asarray(value)
    if (array.dtype.kind not in kinds or array.ndim != len(shape)
            or any(size is not None and size != actual for size, actual in zip(shape, array.shape, strict=True))):
        raise ValueError(f'invalid {name}')
    return array


def _unique(name, ids):
    if np.any(ids < 0) or len(np.unique(ids)) != len(ids):
        raise ValueError(f'negative or duplicate {name}')


def _particles(data, env_id, valid, mass):
    environments = _field('env_id', env_id, (None,))
    _unique('env_id', environments)
    mask = _field('valid', valid, (len(environments), None), 'b')
    ids = _field('particle_id', data.particle_id, mask.shape)
    masses = _field('mass', mass, mask.shape, 'f')
    for env, live in enumerate(mask):
        _unique('particle_id', ids[env, live])
    return tuple(map(int, environments)), mask & np.isfinite(masses) & (masses > 0)


def bind_sph_sources(motion_version, data, *, env_id, boundary_id, body_id, wall_body_id):
    """Use current SPH boundary pairs, not cell ordering or cached fluid pairs.

    The caller supplies the refreshed pair mask. No distance test or force
    threshold is applied; a valid source may carry a zero reaction.
    """
    ports = bind_sph_rigid_ports(motion_version, boundary_id=boundary_id, body_id=body_id,
                                boundary_valid=data.boundary_valid, wall_id=data.wall_id,
                                wall_body_id=wall_body_id)
    environments, active = _particles(data, env_id, data.valid, data.mass)
    count = len(environments)
    generation = _field('generation', data.generation, active.shape)
    if np.any(generation[data.valid] < 0):
        raise ValueError('negative generation')
    enabled = _field('boundary_valid', data.boundary_valid, (count, None), 'b')
    mask = _field('boundary_pair_valid', data.boundary_pair_valid, (count, None), 'b')
    pairs = _field('boundary_pair', data.boundary_pair, (*mask.shape, 2))
    groups = {}
    for env, link in zip(*np.nonzero(mask), strict=True):
        particle, sample = map(int, pairs[env, link])
        if not 0 <= particle < active.shape[1] or not 0 <= sample < enabled.shape[1]:
            raise ValueError('boundary_pair out of range')
        if not active[env, particle] or not enabled[env, sample]:
            continue
        group = groups.setdefault((env, sample), {})
        if particle in group:
            raise ValueError('duplicate boundary_pair')
        group[particle] = Contributor(int(data.particle_id[env, particle]), particle, int(link),
                                      int(generation[env, particle]))
    rows = [[None] * enabled.shape[1] for _ in environments]
    for route in ports.routes:
        if group := groups.get((route.env, route.sample)):
            key = ('sph', environments[route.env], route.boundary_id)
            rows[route.env][route.sample] = Source(key, route.body_id, route.body, route.wall, None,
                                                   tuple(group.values()))
    output = (sph_rigid_exchange.BINDING.segment, 'reaction')
    return ReactionSources(ports.frame, environments, None, output, 'boundary_pos', 'force', tuple(map(tuple, rows)))


def _grid_epochs(data, grid_version, count):
    expected = _field('grid_version', grid_version, (count,))
    if np.any(expected < 1):
        raise ValueError('expected a rebuilt grid_version')
    for name in ('grid_version', 'contact_version', 'response_version'):
        if not np.array_equal(_field(name, getattr(data, name), (count,)), expected):
            raise ValueError(f'stale {name}')
    particles = _field('particle_version', data.particle_version, (count,))
    if np.any((particles != expected) & (particles != expected - 1)):
        raise ValueError('stale particle_version')
    return tuple(map(int, expected))


def bind_mpm_sources(motion_version, data, *, grid_version):
    """Bind MPM/rigid exchange sources after exchange or gather, against the caller's expected grid epochs.

    Only positive-weight links from the rebuilt stencil can support a contact.
    Node numbers are flat grid indices, not contact slots or source identities.
    """
    version = _field('motion_version', motion_version, ()).item()
    if version < 0:
        raise ValueError('negative motion_version')
    environments, active = _particles(data, data.env_id, data.particle_valid, data.particle_mass)
    count = len(environments)
    epochs = _grid_epochs(data, grid_version, count)
    enabled = _field('enabled', data.enabled, (count, None), 'b')
    for name in ('boundary_id', 'boundary_node', 'boundary_body_id'):
        _field(name, getattr(data, name), enabled.shape)
    bodies = _field('rigid_id', data.rigid_id, (count, None))
    mass = _field('grid_mass', data.grid_mass, (count, None), 'f')
    valid = _field('neighbor_valid', data.neighbor_valid, (*active.shape, None), 'b')
    nodes = _field('node_index', data.node_index, valid.shape)
    weight = _field('weight', data.weight, valid.shape, 'f')
    rows = []
    for env, live in enumerate(enabled):
        _unique('rigid_id', bodies[env])
        owners = {int(identity): slot for slot, identity in enumerate(bodies[env])}
        _unique('boundary_id', data.boundary_id[env, live])
        _unique('boundary_node', data.boundary_node[env, live])
        contacts = {}
        row = [None] * len(live)
        for slot in np.flatnonzero(live):
            node = int(data.boundary_node[env, slot])
            owner = int(data.boundary_body_id[env, slot])
            if node >= mass.shape[1] or owner not in owners:
                raise ValueError('unknown boundary_node or boundary_body_id')
            contacts[node] = (slot, owner, {})
        support = active[env, :, None] & valid[env] & (weight[env] > 0)
        for particle, link in zip(*np.nonzero(support), strict=True):
            node = int(nodes[env, particle, link])
            if not 0 <= node < mass.shape[1]:
                raise ValueError('node_index out of range')
            if node not in contacts:
                continue
            group = contacts[node][2]
            if particle in group:
                raise ValueError('duplicate particle-node link')
            group[particle] = Contributor(int(data.particle_id[env, particle]), int(particle), int(link))
        for node, (slot, owner, group) in contacts.items():
            if group and mass[env, node] > 0:
                key = ('mpm', environments[env], int(data.boundary_id[env, slot]))
                row[slot] = Source(key, owner, owners[owner], None, node, tuple(group.values()))
        rows.append(tuple(row))
    output = (mpm_rigid_exchange.BINDING.segment, 'reaction')
    return ReactionSources(version, environments, epochs, output, 'point', 'impulse', tuple(rows))
