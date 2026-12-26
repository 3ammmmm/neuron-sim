"""Metadata-only environment placement and field-relative element addresses."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from types import MappingProxyType

import numpy as np

from neuron_sim.io.archive import archive_shards
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout

OPERATOR = Operator(
    name="environment_shards",
    summary="Place environments on shards and map field rows and records to global and shard-local addresses.",
    reference=(),
    kernel=(),
    static=(),
    host=("Shard", "Address", "EnvironmentShards", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)


def _index(value, limit, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= value < limit:
        raise ValueError(f"invalid {name}: {value}")
    return int(value)


@dataclass(frozen=True)
class Shard:
    global_ids: tuple[int, ...]
    block: int

    @property
    def nenv(self):
        return len(self.global_ids)

    @property
    def padded(self):
        return self.nenv + (-self.nenv) % self.block

    def valid(self, batch):
        """Valid local rows of one physical batch, excluding the padded suffix."""
        start = _index(batch, self.padded // self.block, 'batch') * self.block
        return range(start, min(start + self.block, self.nenv))


@dataclass(frozen=True)
class Address:
    shard: int
    global_span: slice
    local_span: slice


@dataclass(frozen=True)
class EnvironmentShards:
    shards: tuple[Shard, ...]
    locations: tuple[tuple[int, int], ...]
    shapes: Mapping[str, tuple[int, ...]]

    def local(self, env):
        return self.locations[_index(env, len(self.locations), 'environment')]

    def global_id(self, shard, row):
        part = self.shards[_index(shard, len(self.shards), 'shard')]
        return part.global_ids[_index(row, part.nenv, 'local row')]

    def check_inverse(self, groups):
        """Reject stale or misordered local-to-global maps before reassembly."""
        for core, (part, ids) in enumerate(zip(self.shards, groups, strict=True)):
            for row, env in zip(range(part.nenv), ids, strict=True):
                if self.local(env) != (core, row):
                    raise ValueError('incorrect inverse mapping')

    def field(self, name, env):
        """Whole row in the global and shard-local C-order field buffers."""
        shard, row = self.local(env)
        width = prod(self.shapes[name])
        start = int(env) * width
        return Address(shard, slice(start, start + width), slice(row * width, (row + 1) * width))

    def records(self, name, env, slots):
        """Map selected first-axis records, preserving sparse slots and their order."""
        base = self.field(name, env)
        shape = self.shapes[name]
        if not shape:
            raise ValueError(f'{name} has no record axis')
        capacity, *tail = shape
        width = prod(tail)
        result = []
        seen = set()
        for value in slots:
            slot = _index(value, capacity, 'record slot')
            if slot in seen:
                raise ValueError('duplicate record slot')
            seen.add(slot)
            source = base.global_span.start + slot * width
            target = base.local_span.start + slot * width
            result.append(Address(base.shard, slice(source, source + width), slice(target, target + width)))
        return tuple(result)


def build(model, data, groups, *, G=1):
    """Split an unpadded Data batch by core count or ordered vectors of global IDs."""
    nenv = data.nenv
    specs = layout.table(model)
    block = prod(layout.tile_shape(specs['time'], model, G)[:2])
    if isinstance(groups, (int, np.integer)):
        if isinstance(groups, bool) or groups <= 0:
            raise ValueError('expected a positive shard count')
        groups = np.array_split(np.arange(nenv), int(groups))
    parts = []
    seen = {}
    locations = [None] * nenv
    for shard, group in enumerate(groups):
        if np.ndim(group) != 1:
            raise ValueError('expected a vector of global environment IDs')
        ids = tuple(archive_shards._ids(group, seen)) if len(group) else ()
        for row, env in enumerate(ids):
            if env >= nenv:
                raise ValueError('environment outside batch')
            locations[env] = (shard, row)
        parts.append(Shard(ids, block))
    if not parts or len(seen) != nenv:
        raise ValueError('incomplete environment partition')
    shapes = {name: layout.field_shapes(spec, model)[0] for name, spec in specs.items()}
    return EnvironmentShards(tuple(parts), tuple(locations), MappingProxyType(shapes))
