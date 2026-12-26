"""Host checkpoints at a standalone sleep_step boundary, without advancing time."""

from collections.abc import Mapping

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.sleep.sleep_step.static import BINDING, FIELDS

OPERATOR = Operator(
    name="sleep_restart",
    summary="Saves sleep state at a sleep step boundary and restores it into new data when the island topology still matches.",
    reference=(),
    kernel=(),
    static=("save_sleep", "restore_sleep"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)

_LABELS = {'body_island', 'nisland'}
_STATE = tuple(name for name in BINDING.writes if name in BINDING.reads and name not in _LABELS)
_OUTPUT = tuple(name for name in BINDING.writes if name not in BINDING.reads)


def _ids(values, size, name):
    ids = np.arange(size) if values is None else np.asarray(values)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError(f'expected one-dimensional integer {name}')
    if isinstance(values, (list, tuple)) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise ValueError(f'boolean entries in {name}')
    if name == 'body_ids':
        if ids.size != size or np.unique(ids).size != size:
            raise ValueError('expected one distinct body_ids entry per column')
    elif np.any(ids < 0) or np.any(ids >= size):
        raise ValueError(f'{name} outside batch')
    return ids if ids.size else ids.astype(np.intp)


def _validate(data):
    if data.dtype not in (np.float32, np.float64) or data.fixed.ndim != 2 or data.valid.ndim != 2:
        raise ValueError('invalid sleep layout')
    sizes = {'nbody': data.fixed.shape[1], 'nedge': data.valid.shape[1]}
    kinds = {'real': data.dtype, 'int': np.int32, 'bool': np.bool_}
    for spec in FIELDS:
        if spec.name not in BINDING.writes and spec.name not in ('fixed', 'edges', 'valid'):
            continue
        value = getattr(data, spec.name)
        shape = (data.nenv, *(sizes.get(dim, dim) for dim in spec.shape))
        if value.shape != shape or value.dtype != kinds[spec.kind]:
            raise ValueError(f'invalid sleep field: {spec.name}')


def _partition(data, rows):
    """Number dynamic components by first column, ignoring stale step labels."""
    nbody = data.fixed.shape[1]
    labels = np.full((len(rows), nbody), -1, np.int32)
    counts = np.zeros(len(rows), np.int32)
    for index, row in enumerate(rows):
        fixed = data.fixed[row]
        adjacent = [[] for _ in range(nbody)]
        for left, right in data.edges[row, data.valid[row]]:
            if not (0 <= left < nbody and 0 <= right < nbody):
                raise ValueError('valid edge outside body layout')
            if not fixed[left] and not fixed[right]:
                adjacent[left].append(right)
                adjacent[right].append(left)
        group = labels[index]
        for body in np.flatnonzero(~fixed):
            if group[body] != -1:
                continue
            group[body] = counts[index]
            stack = [body]
            while stack:
                for other in adjacent[stack.pop()]:
                    if group[other] == -1:
                        group[other] = counts[index]
                        stack.append(other)
            counts[index] += 1
    return labels, counts


def save_sleep(data, *, body_ids=None):
    """Export independent arrays suitable for np.savez. Default identity is column.

    Save unconsumed events exactly as present, including BAD_STATE holds. A
    successful step already cleared them. Never infer requests from wake bits.
    """
    _validate(data)
    ids = _ids(body_ids, data.fixed.shape[1], 'body_ids')
    labels, _ = _partition(data, range(data.nenv))
    archive = {name: getattr(data, name).copy() for name in _STATE}
    return dict(archive, body_ids=ids.copy(), body_island=labels)


def restore_sleep(archive, data, *, body_ids=None, src_ids=None, dst_ids=None):
    """Restore into new Data, mapping source rows to distinct destinations.

    By default restore all rows in place order; src_ids alone selects the same
    rows on both sides. Supply current inputs separately. Edge order and wiring
    may change within a component, but splits, merges and fixed changes fail.
    Last-step diagnostics are invalidated, not replayed. An archive that is not
    the mapping of save_sleep (or np.load of it) is refused with ValueError.
    """
    _validate(data)
    if not isinstance(archive, Mapping):
        raise ValueError('sleep_restart: archive must be the mapping returned by save_sleep, not '
                         f'{type(archive).__name__}')
    if set(archive) != {*_STATE, 'body_ids', 'body_island'} or archive['body_ids'] is None:
        raise ValueError('invalid sleep archive fields')
    plain = sorted(name for name in archive if name != 'body_ids' and not isinstance(archive[name], np.ndarray))
    if plain:
        raise ValueError(f'invalid sleep archive fields: {plain} are not arrays')
    nbody = data.fixed.shape[1]
    original = _ids(archive['body_ids'], nbody, 'body_ids')
    current = _ids(body_ids, nbody, 'body_ids')
    lookup = {int(identity): col for col, identity in enumerate(original)}
    if lookup.keys() != set(current.tolist()):
        raise ValueError('body identities changed')
    columns = np.array([lookup[int(identity)] for identity in current], dtype=np.intp)
    saved = archive['body_island']
    if saved.ndim != 2 or saved.shape[1] != nbody or saved.dtype != np.int32:
        raise ValueError('invalid archived body_island')
    if src_ids is None and dst_ids is None and len(saved) != data.nenv:
        raise ValueError('batch size changed without explicit row mapping')
    src = _ids(src_ids, len(saved), 'src_ids')
    dst = _ids(src if dst_ids is None else dst_ids, data.nenv, 'dst_ids')
    if len(src) != len(dst) or len(np.unique(dst)) != len(dst):
        raise ValueError('each source needs one distinct destination')
    labels, counts = _partition(data, dst)
    for before, after in zip(saved[src][:, columns], labels, strict=True):
        mapping = {-1: -1}
        for old, new in zip(before, after, strict=True):
            if old < -1 or mapping.setdefault(old, new) != new:
                raise ValueError('incompatible sleep topology')
        if len(set(mapping.values())) != len(mapping):
            raise ValueError('incompatible sleep topology')

    fields = {name: getattr(data, name).copy() for name in BINDING.writes}
    for name in _STATE:
        value = archive[name]
        target = fields[name]
        if value.shape != (len(saved), *target.shape[1:]) or value.dtype != target.dtype:
            raise ValueError(f'invalid archived {name}')
        target[dst] = value[src] if value.ndim == 1 else value[src[:, None], columns]
    fields['body_island'][dst] = labels
    fields['nisland'][dst] = counts
    for name in _OUTPUT:
        fields[name][dst] = 0
    return data.replace(**fields)
