"""Host-side identity and settlement ledger for one FEM/rigid frame."""

from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.shard.shard_state_migration import Shard, Slot, plan_migration

OPERATOR = Operator(
    name="fem_coupling_shard",
    summary="Host-side identity and settlement ledger for one FEM/rigid frame.",
    reference=(),
    kernel=(),
    static=(),
    host=("Attachment", "Window", "CouplingFrame"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class Attachment:
    element_id: int
    node_id: tuple[int, ...]
    body_key: int


def _ids(values, count, name):
    values = np.asarray(values)
    if (values.shape != (count,) or values.dtype.kind not in 'iu' or np.any(values < 0)
            or np.unique(values).size != count):
        raise ValueError(f'invalid {name} identities')
    return tuple(map(int, values))


def _attachments(model):
    nodes = _ids(model.node_id, model.nnode, 'node')
    elements = _ids(model.element_id, model.ntet, 'element')
    bodies = _ids(getattr(model, 'body_key', np.arange(model.nbody)), model.nbody, 'body')
    links = _ids(model.link_id, model.nlink, 'link')
    for slots, shape, lower, limit in ((model.owner, (model.nlink,), -1, model.ntet),
                                       (model.body_id, (model.nlink,), 0, model.nbody),
                                       (model.tets, (model.ntet, 4), 0, model.nnode)):
        if (slots.shape != shape or slots.dtype.kind not in 'iu' or np.any(slots < lower)
                or np.any(slots >= limit)):
            raise ValueError('invalid attachment slots')
    result = {}
    for link, owner, body in zip(links, model.owner, model.body_id, strict=True):
        if owner < 0:
            continue
        corners = tuple(nodes[slot] for slot in model.tets[owner])
        if len(set(corners)) != 4:
            raise ValueError('duplicate tetrahedron corner')
        result[link] = Attachment(elements[owner], corners, bodies[body])
    return MappingProxyType(result)


@dataclass(frozen=True)
class Window:
    env_id: int
    edges: tuple
    staged: tuple = ()
    settled: int = 0

    @property
    def complete(self):
        return self.settled == len(self.edges) - 1


def _partition(shards):
    return tuple(Shard(part.core, part.nenv, tuple(part.rows)) for part in shards)


def _identity(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0


class CouplingFrame:
    """Same-model migration. Each environment owns all its objects and material steps.

    Supply exact clock boundaries per global env_id, including both frame ends.
    A slot is an address, never the identity used to accept a submission.
    """

    def __init__(self, model, shards, start, end, edges):
        self.attachments = _attachments(model)
        self.node_ids = frozenset(node for link in self.attachments.values() for node in link.node_id)
        self.body_keys = frozenset(link.body_key for link in self.attachments.values())
        self._dtype = model.dtype
        self._shards = _partition(shards)
        self._rows = {}
        if not all(map(_identity, edges)):
            raise ValueError('invalid environment identity')
        for move in plan_migration(self._shards, self._shards).transfers:
            times = tuple(edges.get(move.env_id, ()))
            if (len(times) < 2 or times[0] != start or times[-1] != end
                    or not all(isinstance(time, (int, float, np.integer, np.floating))
                               and not isinstance(time, bool) and np.isfinite(time) for time in times)
                    or any(left >= right for left, right in zip(times[:-1], times[1:], strict=True))):
                raise ValueError('invalid material window')
            self._rows[move.target] = Window(move.env_id, times)
        if len(edges) != len(self._rows):
            raise ValueError('unexpected environment')
        self._published = False

    @property
    def rows(self):
        return MappingProxyType(self._rows)

    def migrate(self, shards):
        """Move whole live rows simultaneously; no birth, reset or release mid-frame."""
        target = _partition(shards)
        plan = plan_migration(self._shards, target)
        if any(move.target is None for move in plan.transfers):
            raise ValueError('missing environment')
        self._rows = {move.target: self._rows[move.source] for move in plan.transfers}
        self._shards = target
        return plan

    def _next(self, slot: Slot, env_id, index, start, end, *, settling):
        row = self._rows.get(slot)
        if row is None or not _identity(env_id) or row.env_id != env_id:
            raise ValueError('wrong environment owner')
        expected = row.settled if settling else len(row.staged)
        if (not _identity(index) or index != expected or row.edges[expected:expected + 2] != (start, end)
                or (settling and expected == len(row.staged))):
            raise ValueError('unexpected material substep')
        return row

    def stage(self, slot, env_id, index, start, end, impulses):
        """Snapshot (link_id, world [linear, angular] impulse about COM) pairs.

        Already integrated over this interval. Include zeros for disabled bound links.
        """
        row = self._next(slot, env_id, index, start, end, settling=False)
        loads = {}
        for link, value in impulses:
            if not _identity(link) or link not in self.attachments or link in loads:
                raise ValueError('unknown or duplicate link')
            vector = np.asarray(value)
            if vector.shape != (6,) or vector.dtype != self._dtype or not np.isfinite(vector).all():
                raise ValueError('invalid impulse')
            loads[link] = tuple(vector)
        if loads.keys() != self.attachments.keys():
            raise ValueError('missing link')
        self._rows[slot] = replace(row, staged=(*row.staged, MappingProxyType(loads)))

    def settle(self, slot, env_id, index, start, end):
        """Acknowledge exactly one staged interval, in material clock order."""
        row = self._next(slot, env_id, index, start, end, settling=True)
        self._rows[slot] = replace(row, settled=row.settled + 1)

    def publish(self):
        """Return frame impulses keyed by (env_id, body_key) once, never a partial batch."""
        if self._published or not all(row.complete for row in self._rows.values()):
            raise ValueError('published or incomplete frame')
        result = {}
        with np.errstate(over='raise', invalid='raise'):
            for row in self._rows.values():
                for body in self.body_keys:
                    result[row.env_id, body] = np.zeros(6, self._dtype)
                for step in row.staged:
                    for link, attachment in self.attachments.items():
                        result[row.env_id, attachment.body_key] += step[link]
        self._published = True
        return result
