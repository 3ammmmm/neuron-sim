"""Same-model cloth/rigid resharding from committed cloth_rigid_ports snapshots."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.shard.shard_state_migration import Slot

OPERATOR = Operator(
    name="cloth_coupling_shard",
    summary="Map cloth seams and cloth-to-rigid attachments across cores when environments are resharded.",
    reference=(),
    kernel=(),
    static=(),
    host=("Key", "Location", "Seam", "Attachment", "CouplingMap", "map_cloth_coupling"),
    device_entry=None,
    status="reference",
    internal=False,
)

Key = tuple[int, int]


@dataclass(frozen=True)
class Location:
    row: Slot
    column: int


@dataclass(frozen=True)
class Seam:
    source: Location | None
    target: Location
    edges: tuple[tuple[int, int], ...]
    active: bool
    damage: float


@dataclass(frozen=True)
class Attachment:
    source: Location | None
    target: Location
    face_id: int
    seam_id: int
    body: int
    nodes: tuple[int, ...]
    active: bool
    effective: bool


@dataclass(frozen=True)
class CouplingMap:
    """Keys are (env_id, material seam ID) or (env_id, attachment ID)."""

    rows: Mapping[int, Slot]
    seams: Mapping[Key, Seam]
    attachments: Mapping[Key, Attachment]
    released_attachments: frozenset[Key]


def _columns(ids, name, active=None):
    if ids.ndim != 1 or ids.dtype.kind not in 'iu':
        raise ValueError(f'invalid {name}')
    columns = {}
    for column, value in enumerate(ids):
        identity = int(value)
        if identity == -1 and active is not None and not active[column]:
            continue
        if identity < 0:
            raise ValueError(f'invalid {name}')
        if identity in columns:
            raise ValueError(f'duplicate {name}')
        columns[identity] = column
    return columns


def _check(batch):
    envs = _columns(batch['cloth_env_id'], 'env_id')
    for ids, fields in (
        ('cloth_seam_id', (('cloth_seam_active', 'b', ()), ('cloth_seam_damage', 'f', ()),
                           ('cloth_seam_edges', 'iu', (2, 2)))),
        ('cloth_face_id', (('cloth_faces', 'iu', (3,)), ('exchange_face_active', 'b', ()))),
        ('exchange_attachment_id', (('exchange_active', 'b', ()), ('exchange_attachment_face', 'iu', ()),
                                    ('exchange_attachment_seam', 'iu', ()), ('exchange_body', 'iu', ()))),
    ):
        shape = batch[ids].shape
        if len(shape) != 2 or shape[0] != len(envs):
            raise ValueError(f'invalid {ids} axes')
        for name, kinds, tail in fields:
            value = batch[name]
            if value.shape != shape + tail or value.dtype.kind not in kinds:
                raise ValueError(f'invalid {name}')
    for name in ('cloth_position', 'exchange_xpos'):
        shape = batch[name].shape
        if len(shape) != 3 or shape[0] != len(envs) or shape[2] != 3:
            raise ValueError(f'invalid {name} axes')
    count = batch['cloth_count']
    if (count.shape != (len(envs),) or count.dtype.kind not in 'iu' or np.any(count < 0)
            or np.any(count > batch['cloth_position'].shape[1])):
        raise ValueError('invalid cloth_count')
    return envs


def _nodes(values, count):
    if np.any(values < 0) or np.any(values >= count):
        raise ValueError('invalid node slot')
    return tuple(map(int, values))


def map_cloth_coupling(
    shards: Mapping[int, Mapping[str, np.ndarray]], previous: CouplingMap | None = None,
) -> CouplingMap:
    """Index logical rows per core; pass the last result on every subsequent migration.

    Environment and material seam sets are fixed. Node and connection columns may
    move; body slots are model-local. Replacements require fresh attachment IDs.
    Inactive attachment ID -1 is padding. Missing faces or seam dependencies
    suppress exchange, not the attachment bit.
    """
    rows, seams, attachments = {}, {}, {}
    released = set() if previous is None else set(previous.released_attachments)
    for core, batch in shards.items():
        if isinstance(core, bool) or not isinstance(core, (int, np.integer)) or core < 0:
            raise ValueError('invalid core')
        for env, local in _check(batch).items():
            if env in rows:
                raise ValueError('duplicate env_id across cores')
            row = rows[env] = Slot(int(core), local)
            count = int(batch['cloth_count'][local])
            for identity, column in _columns(batch['cloth_seam_id'][local], 'seam_id').items():
                key = env, identity
                old = previous.seams.get(key) if previous else None
                active = bool(batch['cloth_seam_active'][local, column])
                damage = float(batch['cloth_seam_damage'][local, column])
                if not 0 <= damage <= 1 or (active and damage == 1):
                    raise ValueError('invalid seam damage')
                if old and (damage < old.damage or (active and not old.active)):
                    raise ValueError('seam history rollback')
                edges = tuple(_nodes(edge, count) for edge in batch['cloth_seam_edges'][local, column])
                seams[key] = Seam(old.target if old else None, Location(row, column), edges, active, damage)

            faces = _columns(batch['cloth_face_id'][local], 'face_id')
            links = _columns(batch['exchange_attachment_id'][local], 'attachment_id', batch['exchange_active'][local])
            for identity, column in links.items():
                key = env, identity
                prior = previous.attachments.get(key) if previous else None
                face, seam, body = (int(batch['exchange_' + name][local, column])
                                    for name in ('attachment_face', 'attachment_seam', 'body'))
                if face < 0 or seam < -1 or not 0 <= body < batch['exchange_xpos'].shape[1]:
                    raise ValueError('invalid attachment reference')
                if prior and (face, seam, body) != (prior.face_id, prior.seam_id, prior.body):
                    raise ValueError('rebound attachment requires a new ID')
                active = bool(batch['exchange_active'][local, column])
                if active and key in released:
                    raise ValueError('released attachment reactivated')
                if not active:
                    released.add(key)
                slot = faces.get(face)
                nodes = () if slot is None else _nodes(batch['cloth_faces'][local, slot], count)
                enabled = slot is not None and bool(batch['exchange_face_active'][local, slot])
                dependency = seams.get((env, seam))
                effective = active and enabled and (seam == -1 or (dependency is not None and dependency.active))
                attachments[key] = Attachment(prior.target if prior else None, Location(row, column),
                                              face, seam, body, nodes, active, effective)
    if previous:
        if rows.keys() != previous.rows.keys() or seams.keys() != previous.seams.keys():
            raise ValueError('changed environment or seam set')
        released.update(previous.attachments.keys() - attachments.keys())
    return CouplingMap(MappingProxyType(rows), MappingProxyType(seams), MappingProxyType(attachments),
                       frozenset(released))
