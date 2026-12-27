"""G=1 resident lowering of the full Newton solve, without a host executor.

``build(model)`` returns a resident Plan, so the unit is called by name as a resident composition:
``ns.ops.run("newton_resident_plan", model, data, device="trainium")`` builds the plan with G=1 and runs it
once on the device batch of a Sim. The simulator check drives the plan's kernels through a test executor; the chip
test (``tests/chip/solver/test_newton_resident_plan.py``) runs the by-name call on Trainium after one step of a Sim and
compares the solve with the NumPy step.
"""

import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, layout_constraint
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.solver.newton import solve_newton_iter as iteration
from neuron_sim.solver.newton.solve_newton.static import BINDING
from neuron_sim.types import SolverType

OPERATOR = Operator(
    name="newton_resident_plan",
    summary="Resident plan of the full Newton solve for one environment group.",
    reference=(),
    kernel=("build", "validate"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)


def _leaf(name, context, fields, reads, writes):
    sources = tuple(key for key in reads if all(fields[key].shape))
    targets = tuple(key for key in writes if all(fields[key].shape))
    inputs = tuple(fields[key].slot for key in sources)
    outputs = tuple(fields[key].slot for key in targets)
    context.instructions['DMA'] = len(inputs) + len(outputs)
    function = solve_newton._leaf(tuple(context.shapes), tuple(context.dtypes), context.peak,
                                  inputs, outputs, tuple(context.ops))
    shapes = tuple(context.shapes[index] for index in inputs)
    dtypes = tuple(np.int32 if context.dtypes[index] == nl.int32 else np.float32 for index in inputs)
    return _conv.Kernel(name, sources, targets, 1, context.instructions, context.peak, function,
                        shapes, dtypes, sources, targets)


def _boundaries(model):
    public = layout.table(model)
    start = _conv.Context(1)
    for key in dict.fromkeys(BINDING.reads + BINDING.writes):
        item = public[key]
        shape, _ = layout.field_shapes(item, model)
        if key == 'overflow_count':
            shape = (1, *shape)
        rows, width = (shape + (1, 1))[:2]
        start.fields[key] = start.temp(rows, width, nl.float32 if item.kind == 'real' else nl.int32)
    fields = dict(start.fields)
    solve_newton._initialize(start, model, fields)
    for key in ('prev_cost', 'alpha', 'improvement'):
        start.issue('fill', fields[key], fields[key], 0.)
    initial = _leaf('newton_init', start, fields, BINDING.reads, iteration._STATE)
    auxiliary = {key: resident.Tensor(fields[key].shape, np.int32 if key in iteration._INT else np.float32)
                 for key in initial.output_names if key not in public}

    finish = _conv.Context(1)
    reads = ('qacc', 'Ma', 'fri', 'done', 'solver_niter', 'flags', 'overflow_count', 'efc_aref',
             'efc_J', 'efc_active', 'efc_D', 'efc_frictionloss', 'qfrc_smooth', 'qacc_smooth')
    for key in dict.fromkeys(reads + BINDING.writes):
        tile = fields[key]
        finish.fields[key] = finish.temp(*tile.shape, start.dtypes[tile.slot])
    solve_newton._finish(finish, model, finish.fields)
    final = _leaf('newton_exit', finish, finish.fields, reads, BINDING.writes)
    return initial, auxiliary, final


def build(model, G=1):
    """Return a composable resident Plan. Zero-size public fields have no device port."""
    if type(G) is not int or G != 1:
        raise ValueError('resident Newton requires G=1')
    if model.opt.solver != SolverType.NEWTON or model.opt.noslip_iterations:
        raise NotImplementedError('requires Newton without noslip')
    if layout_constraint.sbuf_bytes(model) > _conv.CAPACITY:
        raise _conv.CapacityError('Newton working set exceeds capacity; reduce max_contact_points')
    initial, auxiliary, final = _boundaries(model)
    budget = int(model.opt.iterations)
    mode = 'validation' if model.opt.tolerance else 'training'
    body = iteration.build(model) if budget else None
    inputs = {key: key for key in initial.input_names}
    current = inputs.copy()
    steps, values, workspace = [], {}, {}

    def append(name, kernel, version):
        sources = {key: current[key] for key in kernel.input_names}
        targets = {key: f'{key}_{version}' for key in kernel.output_names}
        for key, value in targets.items():
            values[value] = auxiliary.get(key, key)
            if kernel is not final:
                workspace[value] = f'{key}_{version % 2}'
        extra = {key: spec for key, spec in auxiliary.items() if key in sources or key in targets}
        steps.append(resident.Stage(name, kernel, sources, targets, model=model, auxiliary=extra))
        current.update(targets)

    append(f'{mode}_init', initial, 0)
    for index in range(1, budget + 1):
        append(f'{mode}_round_{index}', body, index)
    append('exit', final, budget + 1)
    plan = resident.Plan(inputs, values, tuple(steps), steps[-1].outputs.copy(), workspace)
    validate(model, plan)
    return plan


def validate(model, plan):
    """Check temporal dependencies too: the resident plan builder alone accepts older, layout-compatible values."""
    program = resident.build(model, plan)
    if len(program.steps) != model.opt.iterations + 2:
        raise ValueError('wrong Newton iteration budget')
    current = {name: name for name in plan.inputs}
    for index, step in enumerate(program.steps):
        expected = 'newton_init' if index == 0 else iteration.BINDING.segment
        if index == len(program.steps) - 1:
            expected = 'newton_exit'
        if step.model is not model or step.kernel.segment != expected:
            raise ValueError(f'{step.path}: wrong Newton model or stage')
        for port, value in step.inputs.items():
            if current.get(port) != value:
                raise ValueError(f'{step.path}: stale or miswired {port}')
        current.update(step.outputs)
    if program.commits != program.steps[-1].outputs:
        raise ValueError('Newton commits must come from the exit')
    return program
