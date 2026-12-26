"""One resident sleep advance over the model-local step_sleep extension."""

from dataclasses import replace

import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.solver.sleep.sleep_step import kernel as sleep_step

OPERATOR = Operator(
    name="sleep_resident",
    summary="One resident sleep advance over the model-local step_sleep extension.",
    reference=(),
    kernel=("build", "BINDING", "EVENTS", "HISTORY", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

BINDING = step_sleep.BINDING
EVENTS = frozenset(('sleep_wake_request', 'sleep_xfrc_applied', 'sleep_reset'))
HISTORY = frozenset(BINDING.reads).intersection(BINDING.writes) - EVENTS


def build(model) -> resident.Program:
    """Resolve physical ports from the enabled advance, not the base layout."""
    advance = next((item for item in plan.declarations(model)
                    if item.phase == 'advance' and item.binding == BINDING), None)
    if advance is None:
        raise ValueError('sleep advance not enabled')
    physical = sleep_step.build(advance.sleep, G=1)
    kernel = replace(physical, segment=BINDING.segment, reads=BINDING.reads, writes=BINDING.writes,
                     input_names=tuple('sleep_' + name for name in physical.input_names))
    inputs = {name: name for name in kernel.input_names}
    outputs = {name: ('pending_' if name in EVENTS else 'next_') + name for name in kernel.writes}
    auxiliary = {
        spec.name: resident.Tensor(layout.field_shapes(spec, model)[0],
                                   nl.float32 if spec.kind == 'real' else nl.int32)
        for spec in advance.state if spec.name in inputs or spec.name in outputs
    }
    specs = {name: auxiliary[name] for name in inputs}
    specs.update({version: auxiliary[name] for name, version in outputs.items()})
    stage = resident.Stage(BINDING.segment, kernel, inputs, outputs, auxiliary=auxiliary)
    leaf = resident._leaf(stage, model, stage.name, inputs, outputs, specs)
    slots = {version: version for version in outputs.values()}
    return resident.Program((leaf,), specs, slots, outputs.copy())


def bind(model, data) -> resident.Bound:
    """Bind resident extension fields; run swaps history and pending events together."""
    return resident.Bound(build(model), data)
