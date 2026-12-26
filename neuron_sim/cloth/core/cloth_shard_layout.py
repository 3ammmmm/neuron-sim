"""Same-binding cloth copies between separate snapshots of resident G=1 batches."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout
from neuron_sim.runtime.shard import shard_state_migration as migration
from neuron_sim.runtime.plan import StepExtension
from neuron_sim.cloth.core import cloth_step_state as cloth

OPERATOR = Operator(
    name="cloth_shard_layout",
    summary="Plan byte copies of cloth state between snapshots of resident batches.",
    reference=(),
    kernel=(),
    static=(),
    host=("ClothLayout", "Address", "Copy", "build", "plan_copies"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class ClothLayout:
    model: cloth.ClothModel
    fields: tuple[layout.FieldSpec, ...]
    locations: Mapping[int, migration.Slot]


@dataclass(frozen=True)
class Address:
    core: int
    batch: int
    byte_offset: int


@dataclass(frozen=True)
class Copy:
    env_id: int
    field: str
    source: Address
    target: Address
    nbytes: int


def build(model: cloth.ClothModel, extension: StepExtension, shards: Iterable[migration.Shard]) -> ClothLayout:
    """Bind the resolved step_cloth declaration to live logical IDs, never padded rows."""
    if model.reference.dtype != np.float32:
        raise ValueError('resident cloth requires float32')
    binding = replace(cloth.BINDING, segment='cloth_step_entry')
    if extension.phase != 'advance' or extension.binding != binding:
        raise ValueError('expected cloth advance binding')
    expected = tuple(replace(spec, shape=layout.field_shapes(spec, model)[0]) for spec in cloth.FIELDS)
    if extension.state != expected:
        raise ValueError('cloth field declaration does not match model')
    fields = tuple(spec for spec in extension.state if spec.name in binding.reads)
    locations = migration._locations(shards)
    if any(env_id > np.iinfo(np.int32).max for env_id in locations):
        raise ValueError('cloth env_id outside int32')
    return ClothLayout(model, fields, MappingProxyType(locations))


def _address(slot, rows, width):
    batch, row = divmod(slot.local, rows)
    return Address(slot.core, batch, row * width)


def plan_copies(source: ClothLayout, target: ClothLayout, selected: Iterable[int] | None = None) -> tuple[Copy, ...]:
    """Restore selected target IDs (default all), reading the entire old snapshot.

    Offsets are relative to each field's physical batch tensor. Copy whole rows,
    including spare node slots and inactive seams: all references remain local.
    The immutable material model is shared; write-only forces are recomputed.
    """
    if source.model is not target.model:
        raise ValueError('different cloth binding')
    ids = target.locations.keys() if selected is None else migration._ids(selected, 'selected env_id')
    if not ids <= target.locations.keys() or not ids <= source.locations.keys():
        raise ValueError('selected environment missing from source or target')
    slots = [(env, source.locations[env], slot) for env, slot in target.locations.items() if env in ids]
    copies = []
    for spec in source.fields:
        width = layout.bytes_per_partition(spec, source.model, 1)
        if not width:
            continue
        rows = layout.tile_shape(spec, source.model, 1)[0]
        for env_id, old, new in slots:
            copies.append(Copy(env_id, spec.name, _address(old, rows, width), _address(new, rows, width), width))
    return tuple(copies)
