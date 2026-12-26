"""Environment transfers at the commit boundary, before the next prepare."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.cable.core import step_cable
from neuron_sim.runtime.shard.shard_state_migration import Transfer, plan_migration

OPERATOR = Operator(
    name="cable_shard_layout",
    summary="Copy and verify packed cable port slices when environments move between cores.",
    reference=(),
    kernel=(),
    static=(),
    host=("CableField", "active_segments", "CableShardLayout", "cable_shard_layout"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class CableField:
    name: str
    port: str
    start: int
    stop: int
    segments: bool = False

    def view(self, batch):
        values = batch[self.port][..., self.start:self.stop]
        return values[..., :-1, :] if self.segments else values


_FIELDS = (
    CableField('cable_id', 'new_ids', 0, 3),
    CableField('reverse', 'new_ids', 3, 4),
    CableField('node_id', 'new_ids', 4, 7),
    CableField('fixed', 'new_ids', 7, 8),
    CableField('arc', 'restored', 0, 1),
    CableField('position', 'restored', 1, 4),
    CableField('velocity', 'restored', 4, 7),
    CableField('reference_length', 'restored', 7, 8, True),
    CableField('mass', 'restored', 8, 9, True),
    CableField('momentum', 'restored', 9, 12, True),
    CableField('plastic_stretch', 'restored', 12, 13, True),
    CableField('internal_extension', 'restored', 13, 14, True),
    CableField('temperature', 'restored', 14, 15, True),
    CableField('endpoint_id', 'supports', 0, 3),
    CableField('moving', 'supports', 3, 4),
    CableField('reaction', 'diagnostics', 6, 9),
    CableField('length', 'diagnostics', 9, 10, True),
    CableField('tension', 'diagnostics', 11, 12, True),
    CableField('node_controls', 'controls', 0, 8),
    CableField('segment_controls', 'controls', 8, 10, True),
    CableField('initial_length', 'controls', 10, 11, True),
    CableField('speed', 'controls', 11, 12, True),
    CableField('min_length', 'controls', 12, 13, True),
    CableField('max_length', 'controls', 13, 14, True),
)


def active_segments(new_ids):
    """Return the next live slot per lower slot, or -1. ID high digits are signed."""
    live = new_ids[..., 6] >= 0
    size = live.shape[-1]
    slots = np.where(live, np.arange(size), size)
    successor = np.minimum.accumulate(slots[..., ::-1], axis=-1)[..., ::-1][..., 1:]
    return np.where(live[..., :-1] & (successor < size), successor, -1)


@dataclass(frozen=True)
class CableShardLayout:
    """All fields share one row map. Initialization and release belong to the caller."""

    ports: tuple[layout.FieldSpec, ...]
    transfers: tuple[Transfer, ...]
    fields: tuple[CableField, ...] = _FIELDS

    def _views(self, batches, side):
        counts = {}
        for transfer in self.transfers:
            if transfer.action not in ('keep', 'migrate'):
                continue
            slot = getattr(transfer, side)
            counts[slot.core] = max(counts.get(slot.core, 0), slot.local + 1)
        views = {}
        for core, count in counts.items():
            batch = batches[core]
            for spec in self.ports:
                values = batch[spec.name]
                dtype = np.int32 if spec.kind == 'int' else np.float32
                if values.dtype != dtype or values.shape[1:] != spec.shape or len(values) < count:
                    raise ValueError(f'invalid {spec.name} on core {core}')
            views[core] = tuple(field.view(batch) for field in self.fields)
        return views

    def _rows(self, before, after):
        sources = self._views(before, 'source')
        targets = self._views(after, 'target')
        for transfer in self.transfers:
            source, target = transfer.source, transfer.target
            if source is not None and target is not None:
                for field, old, new in zip(self.fields, sources[source.core], targets[target.core], strict=True):
                    yield transfer.env_id, field.name, old[source.local], new[target.local]

    def copy_into(self, before, after):
        """Copy packed port slices into preallocated batches, including in-place cycles."""
        snapshots = [(old.copy(), new) for _, _, old, new in self._rows(before, after)]
        for old, new in snapshots:
            new[...] = old

    def verify(self, before, after):
        """Compare with a retained source snapshot, including inactive storage and signed zeros."""
        for env_id, name, old, new in self._rows(before, after):
            if old.tobytes() != new.tobytes():
                raise ValueError(f'env_id {env_id}: {name} mismatch')


def cable_shard_layout(model, before, after, *, new_ids=(), reset_ids=()):
    """Describe same-model resharding; never remesh or warm-start from tension."""
    expected = step_cable.extension(model)
    declared = [item for item in plan.declarations(model) if item.binding.segment == expected.binding.segment]
    if declared and declared != [expected]:
        raise ValueError('incompatible cable step extension')
    names = {field.port for field in _FIELDS}
    ports = tuple(spec for spec in expected.state if spec.name in names)
    migration = plan_migration(before, after, new_ids=new_ids, reset_ids=reset_ids)
    return CableShardLayout(ports, migration.transfers)
