"""G=1 resident advance for the independent supported-loop exchange."""

import nki
import numpy as np

from neuron_sim.constraint.maximal.maximal_loop_step.static import STATE
from neuron_sim.constraint.maximal.supported_loop_step import kernel as supported_loop_step
from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import device as _device
from neuron_sim.runtime import resident_plan as resident

OPERATOR = Operator(
    name="closed_loop_resident",
    summary="Resident advance of the supported-loop step for one environment group.",
    reference=(),
    kernel=("build", "BINDING", "plan", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

BINDING = schema.BINDING


def plan(model, G=1):
    """Child plan for an enclosing step that owns the local loop tensors."""
    if G != 1:
        raise ValueError('resident loop recovery requires G=1')
    graph = schema.loop_model(model)
    if not graph.nbody:
        return resident.Plan({}, {}, (), {})
    kernel = supported_loop_step.build(model, G=G)
    if not isinstance(kernel.function, nki.Kernel):
        raise TypeError('expected an NKI loop kernel')
    if (kernel.segment, kernel.reads, kernel.writes) != (BINDING.segment, BINDING.reads, BINDING.writes):
        raise ValueError('supported loop binding mismatch')
    state = tuple('loop_' + name for name in STATE)
    reads, writes = (BINDING.reads, BINDING.writes) if graph.nlink else (state, state)
    if (kernel.input_names, kernel.output_names) != (reads, writes):
        raise ValueError('unexpected physical loop ports')
    inputs = {name: name for name in reads}
    outputs = {name: 'next_' + name for name in writes}
    fields = {spec.name: resident.Tensor(tuple(map(int, shape[1:])), _device._physical_dtype(np.dtype(dtype)))
              for spec, shape, dtype in schema.layout(graph, 1, np.float32)
              if spec.name in inputs or spec.name in outputs}
    stage = resident.Stage(BINDING.segment, kernel, inputs, outputs.copy(), auxiliary=fields)
    return resident.Plan({name: fields[name] for name in inputs},
                         {value: fields[name] for name, value in outputs.items()}, (stage,), outputs)


def build(model, G=1):
    """Lower local ports directly: they are not in the public layout table."""
    child = plan(model, G)
    specs = child.inputs | child.values
    steps = tuple(resident._leaf(stage, model, stage.name, stage.inputs, stage.outputs, specs)
                  for stage in child.steps)
    return resident.Program(steps, specs, {name: name for name in child.values}, child.outputs)


def bind(model, data):
    """Rotate all result handles together only after the last batch succeeds."""
    return resident.Bound(build(model), data)
