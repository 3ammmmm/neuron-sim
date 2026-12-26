"""Reversible batched observation slices."""

from math import prod
from typing import NamedTuple

import numpy as np


class FieldSpan(NamedTuple):
    source: str
    start: int
    width: int
    offset: int


class GroupView(NamedTuple):
    values: np.ndarray
    valid: np.ndarray
    columns: np.ndarray


class ObservationLayout(NamedTuple):
    flat: np.ndarray
    valid: np.ndarray
    env_ids: np.ndarray
    spans: dict[str, FieldSpan]
    groups: dict[str, GroupView]
    shapes: dict[str, tuple]

    def restore(self, base, flat=None):
        """Scatter valid canonical slots into copies of base, never from groups."""
        values = self.flat if flat is None else flat
        if values.shape != self.flat.shape or values.dtype != self.flat.dtype:
            raise ValueError("replacement frame must match flat shape and precision")
        restored = {}
        for name, shape in self.shapes.items():
            if base[name].shape != shape or base[name].dtype != values.dtype:
                raise ValueError(f"base shape or precision mismatch: {name}")
            restored[name] = base[name].copy()
        for source, start, width, offset in self.spans.values():
            target = restored[source].reshape(self.shapes[source][0], prod(self.shapes[source][1:]))
            rows, channels = np.nonzero(self.valid[:, offset:offset + width])
            target[self.env_ids[rows], start + channels] = values[rows, offset + channels]
        return restored


def env_observation_layout(sources, fields, groups, *, env_ids=None, env_valid=None,
                           channel_valid=None, fill_value=0) -> ObservationLayout:
    """Pack fields in mapping order, with one canonical writer per source slot.

    Sources are same-precision (E, ...) arrays, flattened in C order per row.
    Fields map names to (source name, start, width); groups map names to ordered
    field names, with repetitions allowed. Group columns index the flat snapshot.
    env_ids selects distinct source rows. Both masks use source order: env_valid
    is (E,), channel_valid maps source names to boolean arrays broadcastable to
    their source (use history.valid[..., None] for a history.view).
    """
    if not sources:
        raise ValueError("at least one source is required")
    first = next(iter(sources.values()))
    if not first.ndim or first.dtype not in (np.float32, np.float64):
        raise ValueError("expected batched float32 or float64 sources")
    nenv = first.shape[0]
    masks = {} if channel_valid is None else channel_valid
    if masks.keys() - sources.keys():
        raise ValueError("unknown channel mask source")
    data = {}
    valid = {}
    for name, array in sources.items():
        if array.shape[:1] != (nenv,) or array.dtype != first.dtype:
            raise ValueError("sources must share batch size and precision")
        data[name] = array.reshape(nenv, prod(array.shape[1:]))
        mask = np.asarray(masks.get(name, True))
        if mask.dtype != np.bool_:
            raise ValueError("channel masks must be boolean")
        valid[name] = np.broadcast_to(mask, array.shape).reshape(data[name].shape)

    ids = np.arange(nenv) if env_ids is None else np.asarray(env_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("env_ids must be an integer vector")
    if np.any(ids < 0) or np.any(ids >= nenv) or np.unique(ids).size != ids.size:
        raise ValueError("env_ids must be distinct and in bounds")
    ids = ids.astype(np.intp)
    active = np.ones(nenv, bool) if env_valid is None else np.asarray(env_valid)
    if active.shape != (nenv,) or active.dtype != np.bool_:
        raise ValueError("env_valid must have one boolean per source row")

    spans = {}
    total = 0
    for name, (source, start, width) in fields.items():
        if any(isinstance(num, (bool, np.bool_)) or not isinstance(num, (int, np.integer)) for num in (start, width)):
            raise ValueError("field bounds must be integers")
        start, width = int(start), int(width)
        if start < 0 or width < 0 or start + width > data[source].shape[1]:
            raise ValueError(f"field outside source: {name}")
        for other in spans.values():
            if source == other.source and max(start, other.start) < min(start + width, other.start + other.width):
                raise ValueError("overlapping fields; repeat fields in groups instead")
        spans[name] = FieldSpan(source, start, width, total)
        total += width

    flat = np.full((ids.size, total), fill_value, dtype=first.dtype)
    bits = np.empty(flat.shape, bool)
    for source, start, width, offset in spans.values():
        dst = slice(offset, offset + width)
        src = slice(start, start + width)
        bits[:, dst] = active[ids, None] & valid[source][ids, src]
        np.copyto(flat[:, dst], data[source][ids, src], where=bits[:, dst])

    views = {}
    for name, members in groups.items():
        indices = []
        for member in members:
            span = spans[member]
            indices.extend(range(span.offset, span.offset + span.width))
        columns = np.asarray(indices, dtype=np.intp)
        view = GroupView(flat[:, columns], bits[:, columns], columns)
        for array in view:
            array.flags.writeable = False
        views[name] = view
    ids.flags.writeable = bits.flags.writeable = False
    return ObservationLayout(flat, bits, ids, spans, views, {name: array.shape for name, array in sources.items()})
