"""Static G=1 assembly bindings with only the production compaction exits exported."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import ContactLayout, make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
from neuron_sim.runtime.resident_plan import Plan, Stage

_MAXCONPAIR = 50


@dataclass(frozen=True)
class ContactOverflow:
    """One invocation. Pair slices index candidates, not compacted contact rows."""

    layout: ContactLayout
    pair_slots: tuple[slice, ...]
    pair_limits: tuple[int, ...]
    truncated_dims: tuple[int, ...]
    overflow_bit: int | None
    counter_column: int | None
    plan: Plan


def build(model):
    """Bind actual physical ports; ncon is freshly written, diagnostics are read-modify-write."""
    assembly = contact_assemble.build(model)
    layout = make_contact_layout(model.cast(np.float32))
    if not assembly.steps:
        return ContactOverflow(layout, (), (), (), None, None, Plan({}, {}, (), {}))

    pairs = sorted(entry for entries in layout.candidates.values() for entry in entries)
    pair_slots = tuple(slice(start, start + width) for _, start, width in pairs)
    pair_limits = tuple(min(width, _MAXCONPAIR) for _, _, width in pairs)
    truncated = tuple(sorted(set(map(int, layout.pair_dim)) - layout.uncapped_candidates.keys()))

    inputs, values, latest, steps = {}, {}, {}, []
    for index, leaf in enumerate(assembly.steps):
        reads = {}
        for port in leaf.input_names:
            if port not in latest:
                inputs[port] = latest[port] = port
            reads[port] = latest[port]
        writes = {port: f'{port}_{index}' for port in leaf.output_names}
        values.update((local, port) for port, local in writes.items())
        steps.append(Stage(f'assembly_{index}', leaf, reads, writes))
        latest.update(writes)

    binding = _contact_compact.BINDING
    final = steps[-1]
    # A fused leaf names compaction by its unit ('contact_compact'), the streamed leaf by its segment
    # ('_contact_compact'); the registry drops leading underscores, so both are the same unit.
    if final.target.regions[-1].lstrip('_') != binding.segment.lstrip('_'):
        raise ValueError('assembly does not end in contact compaction')
    commits = {port: final.outputs[port] for port in binding.writes if port in final.outputs}
    bit = flags.bit('CONTACT_OVERFLOW') if 'flags' in commits else None
    column = flags.counter_index('contact_overflow') if 'overflow_count' in commits else None
    plan = Plan(inputs, values, tuple(steps), commits)
    return ContactOverflow(layout, pair_slots, pair_limits, truncated, bit, column, plan)
