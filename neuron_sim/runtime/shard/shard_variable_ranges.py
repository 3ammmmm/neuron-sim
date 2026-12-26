"""Static, slot-preserving transfers between a global batch and one shard.

Offsets are records in a flattened field, not bytes. Multiply by the field
width for scalar offsets. Reverse the two ranges to scatter. Data references
(efc_id for contact rows, contact_cand and ten_wrapadr) stay environment-local;
only flattened indices need a change of base.
"""

from dataclasses import dataclass
from math import prod
from operator import index

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, layout_constraint, layout_contact

OPERATOR = Operator(
    name="shard_variable_ranges",
    summary="Plan slot-preserving record ranges that move variable-size fields between a global batch and one shard.",
    reference=(),
    kernel=(),
    static=(),
    host=("Transfer", "RecordGroup", "VariableRanges", "plan_variable_ranges"),
    device_entry=None,
    status="reference",
    internal=False,
)


def _natural(value, name):
    if isinstance(value, (bool, np.bool_)) or index(value) < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return index(value)


@dataclass(frozen=True)
class Transfer:
    global_env: int
    local_env: int
    capacity: int

    @property
    def source(self):
        return range(self.global_env * self.capacity, (self.global_env + 1) * self.capacity)

    @property
    def target(self):
        return range(self.local_env * self.capacity, (self.local_env + 1) * self.capacity)

    @property
    def flat_delta(self):
        return self.target.start - self.source.start

    def window(self, offset, count):
        """Bound a supplied record interval before slicing (never clip to capacity)."""
        start = _natural(offset, 'offset')
        stop = start + _natural(count, 'count')
        if stop > self.capacity:
            raise ValueError('record interval exceeds environment capacity')
        return self.source[start:stop], self.target[start:stop]


@dataclass(frozen=True)
class RecordGroup:
    """Field widths and source Data references shared by all mapped environments.

    A mask selects individual slots (nonnegative candidate or true active bit),
    never a dense prefix. Without a count field, count the selected slots.
    An offset field pairs with its count per tendon. No selectors means copy all.
    """

    fields: tuple[tuple[str, int], ...]
    capacity: int
    transfers: tuple[Transfer, ...]
    mask: str | None = None
    count: str | None = None
    offset: str | None = None


@dataclass(frozen=True)
class VariableRanges:
    physical_envs: int
    padding: tuple[int, ...]
    counts: RecordGroup
    contacts: RecordGroup
    rows: RecordGroup
    tendons: RecordGroup
    points: RecordGroup
    contact_efc_address: tuple[int, ...]


def plan_variable_ranges(model, nenv, physical_envs, mapping):
    """Plan one shard from explicit (global, local) pairs; holes are padding.

    The caller owns partitioning. No Data or per-step values enter the plan.
    contact_efc_address[slot] is the local first row on both sides (-1 if
    absent); for a flat row address add the respective row range start.
    """
    nenv = _natural(nenv, 'nenv')
    physical_envs = _natural(physical_envs, 'physical_envs')
    sources, targets = set(), set()
    pairs = []
    for source, target in mapping:
        source = _natural(source, 'global environment')
        target = _natural(target, 'local environment')
        if source >= nenv or target >= physical_envs:
            raise ValueError('environment outside batch')
        if source in sources or target in targets:
            raise ValueError('duplicate environment in shard mapping')
        sources.add(source)
        targets.add(target)
        pairs.append((source, target))

    specs = layout.table(model)
    contacts = layout_contact.make_contact_layout(model)
    rows = layout_constraint.make_constraint_layout(model)

    def shape(name):
        return layout.field_shapes(specs[name], model)[0]

    def group(names, capacity, packing=1, **refs):
        fields = []
        for name in names:
            dimensions = shape(name) or (1,)
            width, remainder = divmod(prod(dimensions[1:]), packing)
            if dimensions[0] * packing != capacity or remainder:
                raise ValueError(f'{name}: incompatible record layout')
            fields.append((name, width))
        transfers = tuple(Transfer(source, target, capacity) for source, target in pairs)
        return RecordGroup(tuple(fields), capacity, transfers, **refs)

    contact_fields = (name for name in specs if name.startswith('contact_'))
    row_fields = (name for name in specs if name.startswith('efc_'))
    wraps, per_wrap = shape('wrap_obj')
    return VariableRanges(
        physical_envs, tuple(env for env in range(physical_envs) if env not in targets),
        group(('ncon',), 1),
        group(contact_fields, contacts.ncon_max, mask='contact_cand', count='ncon'),
        group(row_fields, rows.nefc_max, mask='efc_active'),
        group(('ten_wrapadr', 'ten_wrapnum'), shape('ten_wrapnum')[0]),
        group(('wrap_obj', 'wrap_xpos'), wraps * per_wrap, per_wrap, offset='ten_wrapadr', count='ten_wrapnum'),
        tuple(map(int, rows.contact_efc_address)),
    )
