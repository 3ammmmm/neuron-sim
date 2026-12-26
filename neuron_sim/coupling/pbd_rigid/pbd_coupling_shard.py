"""Host indices and committed records for resharding PBD rigid attachments."""

from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.coupling.pbd_rigid.pbd_rigid_ports import _slots
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import History
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_coupling_shard",
    summary="Host indices and committed records for resharding PBD rigid attachments.",
    reference=(),
    kernel=(),
    static=(),
    host=("CouplingShard", "Indices", "CouplingMigration", "migrate_coupling"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class CouplingShard:
    """One core's rows and shared ID tables. Fixed nodes are valid nodes.

    History.valid denotes solved sources or eligible destinations. Optional
    adopted (E,C) selects committed world linear/angular impulses (E,C,6).
    Neither record is a request to apply an impulse or start a solver.
    """

    core: int
    env_id: np.ndarray
    active: np.ndarray
    node_id: np.ndarray
    rigid_id: np.ndarray
    valid: np.ndarray
    body_valid: np.ndarray
    history: History
    adopted: np.ndarray | None = None
    reaction: np.ndarray | None = None


@dataclass(frozen=True)
class Indices:
    """Peer (core, local row, slot) or all -1; local endpoints in canonical ID order."""

    node: np.ndarray
    rigid: np.ndarray
    link: np.ndarray
    bindings: np.ndarray
    body_id: np.ndarray


@dataclass(frozen=True)
class CouplingMigration:
    forward: dict[int, Indices]
    reverse: dict[int, Indices]
    shards: dict[int, CouplingShard]


def _check(value, shape, kind, name):
    if value.shape != shape or value.dtype.kind not in kind:
        raise ValueError(f'invalid {name}')
    if kind == 'iu' and np.any(value < 0):
        raise ValueError(f'negative {name}')


def _table(values, name):
    _check(values, (len(values),), 'iu', name)
    slots = {int(key): slot for slot, key in enumerate(values)}
    if len(slots) != len(values):
        raise ValueError(f'duplicate {name}')
    return slots


def _prepare(batch, source):
    history = batch.history
    tables = tuple(_table(values, name) for values, name in (
        (batch.node_id, 'node_id'), (batch.rigid_id, 'rigid_id'), (history.link_id, 'link_id')))
    rows = len(batch.env_id)
    count = len(history.link_id)
    shape = (rows, count)
    _check(batch.active, (rows,), 'b', 'active')
    _check(batch.valid, (rows, len(batch.node_id)), 'b', 'valid')
    _check(batch.body_valid, (rows, len(batch.rigid_id)), 'b', 'body_valid')
    _check(history.valid, shape, 'b', 'history.valid')
    _check(history.generation, shape, 'iu', 'generation')
    _check(history.rigid_id, (count,), 'iu', 'history.rigid_id')
    if history.node_id.ndim != 2 or not history.node_id.shape[1]:
        raise ValueError('invalid endpoint width')
    width = history.node_id.shape[1]
    _check(history.node_id, (count, width), 'iu', 'history.node_id')
    order = history.node_id.argsort(axis=1)
    nodes = np.take_along_axis(history.node_id, order, axis=1)
    bindings = _slots(batch.node_id, nodes)
    bodies = _slots(batch.rigid_id, history.rigid_id)
    eligible = (history.valid & batch.active[:, None] & batch.valid[:, bindings].all(-1)
                & batch.body_valid[:, bodies])
    if np.any((nodes[:, 1:] == nodes[:, :-1]) & eligible.any(axis=0)[:, None]):
        raise ValueError('duplicate endpoint')
    dtype = history.multiplier.dtype
    if dtype not in (np.float32, np.float64):
        raise ValueError('invalid precision')
    for name, tail in (('weights', (width,)), ('local_anchor', (3,)), ('compliance', ()), ('multiplier', (3,))):
        field = getattr(history, name)
        if field.shape != shape + tail or field.dtype != dtype:
            raise ValueError(f'invalid {name}')
        if (source or name != 'multiplier') and not np.isfinite(field[eligible]).all():
            raise ValueError(f'nonfinite {name}')
    if source and (batch.adopted is not None or batch.reaction is not None):
        if batch.adopted is None or batch.reaction is None:
            raise ValueError('expected adopted and reaction together')
        _check(batch.adopted, shape, 'b', 'adopted')
        if (batch.reaction.shape != shape + (6,) or batch.reaction.dtype != dtype
                or not np.isfinite(batch.reaction[eligible & batch.adopted]).all()):
            raise ValueError('invalid reaction')
    canonical = history._replace(node_id=nodes, weights=np.take_along_axis(history.weights, order[None], axis=2),
                                 valid=eligible)
    maps = [np.full((rows, len(table), 3), -1, np.intp) for table in tables]
    return replace(batch, history=canonical), tables, Indices(*maps, bindings, bodies)


def _layout(batches, source):
    locations, indices, outputs = {}, {}, {}
    for batch in batches:
        core = batch.core
        if (isinstance(core, bool) or not isinstance(core, (int, np.integer))
                or not 0 <= int(core) <= np.iinfo(np.intp).max or core in indices):
            raise ValueError('invalid or duplicate core')
        batch, tables, indices[core] = _prepare(batch, source)
        if not source:
            history = History(*(field.copy() for field in batch.history))
            history.valid.fill(False)
            history.multiplier.fill(0)
            outputs[core] = CouplingShard(
                core, batch.env_id.copy(), batch.active.copy(), batch.node_id.copy(), batch.rigid_id.copy(),
                batch.valid.copy(), batch.body_valid.copy(), history, np.zeros_like(history.valid),
                np.zeros((*history.valid.shape, 6), history.multiplier.dtype))
        for key, row in _table(batch.env_id, 'env_id').items():
            if key in locations:
                raise ValueError('duplicate env_id across cores')
            locations[key] = batch, row, tables
    return locations, indices, outputs


def _same_link(old, origin, new, target):
    return (old.valid[origin] and new.valid[target]
            and int(old.generation[origin]) == int(new.generation[target])
            and int(old.rigid_id[origin[1]]) == int(new.rigid_id[target[1]])
            and tuple(map(int, old.node_id[origin[1]])) == tuple(map(int, new.node_id[target[1]]))
            and old.compliance[origin] == new.compliance[target]
            and np.array_equal(old.weights[origin], new.weights[target])
            and np.array_equal(old.local_anchor[origin], new.local_anchor[target]))


def migrate_coupling(before, after) -> CouplingMigration:
    """Match immediate snapshots by global env_id, independent of batch order.

    Destination payloads are ignored. Feed only the returned shards (or newer
    commits) into subsequent moves; increment generation for same-ID rebuilds.
    """
    sources, forward, _ = _layout(before, True)
    targets, reverse, result = _layout(after, False)
    for key, (new, row, tables) in targets.items():
        out = result[new.core]
        if not new.active[row] or key not in sources:
            continue
        old, previous, lookup = sources[key]
        if not old.active[previous]:
            continue
        if old.history.multiplier.dtype != new.history.multiplier.dtype:
            raise ValueError('precision changed')
        send, receive = forward[old.core], reverse[new.core]
        for axis, (name, mask) in enumerate((('node', 'valid'), ('rigid', 'body_valid'), ('link', None))):
            for identity, slot in tables[axis].items():
                peer = lookup[axis].get(identity)
                if peer is None:
                    continue
                origin, target = (previous, peer), (row, slot)
                if mask is not None:
                    if not getattr(old, mask)[origin] or not getattr(new, mask)[target]:
                        continue
                else:
                    if not _same_link(old.history, origin, new.history, target):
                        continue
                    out.history.valid[target] = True
                    out.history.multiplier[target] = old.history.multiplier[origin]
                    if old.adopted is not None and old.adopted[origin]:
                        out.adopted[target] = True
                        out.reaction[target] = old.reaction[origin]
                getattr(send, name)[origin] = new.core, row, slot
                getattr(receive, name)[target] = old.core, previous, peer
    return CouplingMigration(forward, reverse, result)
