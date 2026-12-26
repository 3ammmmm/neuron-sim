"""Device-resident RK4 with immutable stage-zero and derivative versions."""

from types import SimpleNamespace

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.runtime import conv as _conv, device as _device
from neuron_sim.rigid.integrators import rk4_plan as rk
from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor
from neuron_sim.rigid.integrators.integrate_rk4.static import stage_model

OPERATOR = Operator(
    name="resident_rk4",
    summary="Build the device-resident RK4 plan with immutable stage-zero and derivative versions.",
    reference=(),
    kernel=("build",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _snapshot(model, project):
    widths = dict(qpos=model.nq, qvel=model.nv, act=model.na, time=1, qacc=model.nv, act_dot=model.na)
    if project:
        widths['actuator_length'] = model.nout
    context = _conv.Context(1)
    ports = [(name, context.temp(1, width)) for name, width in widths.items() if width]
    return rk._leaf('rk4_snapshot', context, ports, ports)


def _pack(width):
    context = _conv.Context(1)
    rows = [(f'rate_{index}', context.temp(1, width)) for index in range(4)]
    packed = context.temp(4, width)
    for index, (_, tile) in enumerate(rows):
        context.issue('copy', packed.rows(index, 1), tile)
    return rk._leaf('rk4_pack', context, rows, [('rates', packed)])


def _forward(model):
    for step in plan.forward_steps(plan.build_plan(model)):
        if step.kind in ('copy', 'zero'):
            field = step.name.split(' <- ')[0]
            shapes = {field: layout.field_shapes(layout.table(model)[field], model)}
            yield step.kind + '_' + field, _device._movement(step, SimpleNamespace(fields=shapes))
            continue
        module_name = 'solve_cg_resident_plan' if step.name == 'solve_cg' else step.name
        module = ops.locate(module_name, 'kernel')
        builder = getattr(module, 'build_resident', module.build)
        yield step.name, builder(model, 1)


def build(model, scalar, commit):
    dynamics = stage_model(model)
    half, full, rotation, finish = rk.stage_kernels(model, 1, scalar)
    forward = tuple(_forward(dynamics))
    inputs, values, steps, current = {}, {}, [], {}

    def append(label, target, effective, bindings, auxiliary=None):
        if isinstance(target, Plan):
            reads, writes = target.inputs, target.outputs
        else:
            reads, writes = rk._inputs(target), rk._outputs(target)
        sources = {}
        for port in reads:
            sources[port] = bindings[port] if port in bindings else inputs.setdefault(port, port)
        outputs = {port: f'{label}_{port}' for port in writes}
        auxiliary = auxiliary or {}
        values.update((value, auxiliary.get(port, port)) for port, value in outputs.items())
        steps.append(Stage(label, target, sources, outputs, effective, auxiliary))
        return outputs

    initial = append('initial', _snapshot(model, 'actuator_length' in commit.reads), model, {})
    current.update(initial)
    fields = dict(position_rate='qvel', previous_qacc='qacc', previous_act_dot='act_dot')
    if not model.na:
        del fields['previous_act_dot']
    history = [{port: initial[field] for port, field in fields.items()}]
    for number, kernel in enumerate((half, half, full), 1):
        prefix = f'stage{number}_'
        current.update(append(prefix + 'state', kernel, model, initial | history[-1], fields))
        tangent = current['qvel']
        if rotation is not None:
            tangent = append(prefix + 'rotation', rotation, model, current | {'initial_qpos': initial['qpos']},
                             {'initial_qpos': 'qpos', 'position_rate': 'qvel'})['position_rate']
        for name, leaf in forward:
            current.update(append(prefix + name, leaf, dynamics, current))
        rates = {port: current[field] for port, field in fields.items()}
        rates['position_rate'] = tangent
        history.append(rates)

    packed, specs, packers = {}, {}, {}
    for port, field in fields.items():
        width = model.na if field == 'act_dot' else model.nv
        specs[port] = Tensor((4, width))
        if width not in packers:
            packers[width] = _pack(width)
        rows = {f'rate_{index}': rates[port] for index, rates in enumerate(history)}
        auxiliary = dict.fromkeys(rows, field) | {'rates': specs[port]}
        packed[port] = append('pack_' + port, packers[width], model, rows, auxiliary)['rates']
    state = append('finish', finish, scalar, initial | packed, specs)
    final = initial | state | packed
    outputs = state | append('commit', commit, model, final, {'previous_qacc': specs['previous_qacc']})
    if model.na:
        outputs['act_dot'] = current['act_dot']
    return Plan(inputs, values, tuple(steps), outputs)
