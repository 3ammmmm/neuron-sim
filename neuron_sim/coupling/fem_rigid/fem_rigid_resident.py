"""A typed, standalone FEM frame. Rigid motion is a read-only frame snapshot."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.cloth.seams.cloth_tear_topology.kernel import _execute as _execute_commit, _issue
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.fem.core.fem_nodal_step import kernel as fem_nodal_step
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import kernel as fem_rigid_exchange
from neuron_sim.fem.core import fem_step_entry
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as exchange
from neuron_sim.coupling.wiring import _finite
from neuron_sim.fem.core import fem_step_state as fem
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="fem_rigid_resident",
    summary="A typed, standalone FEM frame with rigid motion as a read-only frame snapshot.",
    reference=(),
    kernel=("build", "IMPULSES", "BINDING", "emit", "program", "frame"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

IMPULSES = {
    'node_impulse': 'node_force', 'node_reaction_impulse': 'node_reaction',
    'body_impulse': 'body_force', 'angular_impulse': 'body_torque',
    'body_reaction_impulse': 'body_reaction', 'torque_reaction_impulse': 'torque_reaction',
}
_COMMON = (*fem.MOTION, 'valid', 'fixed', 'dt', 'inv_mass', *IMPULSES.values())
# the body fields the frame reads; a NaN or an Inf in one of them holds the environment (as on cpu)
_POSE = ('xipos', 'subtree_com', 'cvel', 'xquat', 'cdof')
# a (1, 1) local flag per environment: 1.0 where every field of _POSE is finite
_FLAG = resident.Tensor(())
_SETTLED = ('body_impulse', 'angular_impulse', 'support_impulse', 'support_angular_impulse')
# the traces of a held row whose fallback is its position, and the node-sized link traces (kept in their own leaf)
_NODE_TRACES = ('link_node_force', 'link_node_reaction', 'substep_position')
BINDING = Binding('fem_rigid_commit', (*_COMMON, 'elastic_force', 'viscous_force', 'nodal_load'),
                  (*fem.MOTION, 'total_force', 'reaction', *IMPULSES))


def emit(cx, tets, fields, history, first):
    """Commit from the left endpoint, never from the unloaded predictor."""
    if history:
        local, external = fields['element_force'], fields['node_force']
    else:
        local = cx.binary('add', fields['elastic_force'], fields['viscous_force'])
        external = cx.binary('add', fields['nodal_load'], fields['node_force'])
    _, total, position, velocity = fem_nodal_step.emit(
        cx, tets, local, fields['valid'], external, fields['inv_mass'], fields['fixed'],
        fields['position'], fields['velocity'], fields['dt'])
    reaction = cx.binary('fill', total, 0.)
    opposite = cx.binary('neg', total)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), opposite.cols(axis), fields['fixed'])
    results = [position, velocity, total, reaction]
    duration = fields['dt'].rows(0, 1)
    for name, source in IMPULSES.items():
        load = fields[source]
        value = cx.temp(*load.shape)
        for axis in range(3):
            cx.issue('mul_rows', value.cols(axis), load.cols(axis), duration)
        if not first:
            cx.issue('add', value, fields[name], value)
        results.append(value)
    return results


def _commit(mesh, specs, history, first):
    reads = (*_COMMON, 'element_force') if history else BINDING.reads
    if not first:
        reads += tuple(IMPULSES)
    cx = _conv.Context(1)
    fields = {}
    for name in reads:
        spec = specs[name]
        rows, *tail = spec.shape
        fields[name] = cx.temp(rows, prod(tail), nl.int32 if spec.dtype == np.int32 else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, mesh.tets, fields, history, first))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(position, velocity, valid, fixed, dt, inv_mass, node, support, force, torque, linear, angular,
               local, extra0=None, extra1=None, extra2=None, extra3=None, extra4=None, extra5=None,
               extra6=None, extra7=None):
        args = (position, velocity, valid, fixed, dt, inv_mass, node, support, force, torque, linear, angular,
                local, extra0, extra1, extra2, extra3, extra4, extra5, extra6, extra7)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, 1, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:count], tuple(specs[name].dtype.type for name in reads))


def build(mesh, links, nsubstep, *, history=False):
    """Return a G=1 child Plan for a FEM step mesh and aligned exchange model.

    dt_i is the FEM step nodal tile of one common nonnegative duration (uniform
    across the batch for history); active_i selects the links at that endpoint.
    Only motion and, in history mode, constitutive state feed the next frame.
    Unprefixed loads are last-sample diagnostics, impulses span exactly one frame.
    """
    if isinstance(nsubstep, bool) or not isinstance(nsubstep, (int, np.integer)) or nsubstep < 1:
        raise ValueError('expected a positive substep count')
    if mesh.dtype != np.float32 or links.dtype != np.float32:
        raise TypeError('expected float32 models')
    if not links.nbody or any(not np.array_equal(getattr(mesh, key), getattr(links, key))
                              for key in ('node_id', 'element_id', 'tets')):
        raise ValueError('expected aligned mesh and rigid slots')
    specs = {}
    for model, fields in ((mesh, fem.FIELDS), (links, exchange.FIELDS)):
        for field in fields:
            shape = layout.field_shapes(field, model)[0]
            if all(shape):
                specs[field.name] = resident.Tensor(shape, np.float32 if field.kind == 'real' else np.int32)
    specs.update({name: specs[source] for name, source in IMPULSES.items()})
    sample = fem_rigid_exchange.build(links)
    response = fem_step_entry.build(mesh, history=history)
    initial = _commit(mesh, specs, history, True)
    accumulate = _commit(mesh, specs, history, False) if nsubstep > 1 else None
    inputs, values, current, workspace, steps = {}, {}, {}, {}, []

    def stage(kind, target, model, index):
        label = f'{kind}_{index}'
        reads = {}
        for port in target.input_names or target.reads:
            key = f'{port}_{index}' if port in ('dt', 'active') else port
            if key not in current:
                inputs[key] = specs[port]
            reads[port] = current.get(key, key)
        writes = {}
        for port in target.output_names or target.writes:
            key = writes[port] = f'{label}_{port}'
            values[key] = specs[port]
            workspace[key] = f'{kind}_{port}_{index % 2}'
            if kind != 'material' or port not in (*fem.MOTION, 'total_force', 'reaction'):
                current[port] = key
        auxiliary = {port: specs[port] for port in (reads | writes) if port not in resident._fields(model)}
        steps.append(resident.Stage(label, target, reads, writes, model, auxiliary))

    for index in range(nsubstep):
        stage('exchange', sample, links, index)
        stage('material', response, mesh, index)
        stage('commit', initial if index == 0 else accumulate, mesh, index)
    for key in current.values():
        del workspace[key]
    return resident.Plan(inputs, values, tuple(steps), current, workspace)


def program(plan):
    """Lower the flat typed plan for resident.Bound without public Data fields."""
    specs = dict(plan.inputs)
    leaves = []
    for stage in plan.steps:
        specs.update({key: plan.values[key] for key in stage.outputs.values()})
        leaves.append(resident._leaf(stage, stage.model, stage.name, stage.inputs, stage.outputs, specs))
    slots = {key: plan.workspace.get(key, key) for key in plan.values}
    return resident.Program(tuple(leaves), specs, slots, plan.outputs)


def _hold(name, inputs, fallbacks, rows=None):
    """A leaf that holds the rows whose ``body_finite`` input is 0.

    ``inputs`` maps a port to its Tensor: ``body_finite``, ``new_<x>`` for each ``x`` of ``fallbacks``, and the
    ports the fallbacks name. Output ``next_<x>`` is ``new_<x>`` where ``body_finite`` is 1; elsewhere it is the
    input port ``fallbacks[x]`` names (a tile of one row broadcasts over the rows of ``new_<x>``) or the number
    ``fallbacks[x]``. ``rows`` maps a port to the ``(rows, width)`` tile it is read into (same element count). The
    outputs are the ``new_`` tiles, overwritten in place in the held rows only.
    """
    rows = rows or {}
    context = _conv.Context(1)
    fields = {}
    for port, spec in inputs.items():
        count, *tail = spec.shape or (1,)
        shape = rows.get(port, (count, prod(tail)))
        if prod(shape) != prod(spec.shape):
            raise ValueError(f'{name}: {port} has {prod(spec.shape)} elements, not {shape}')
        fields[port] = context.temp(*shape, nl.int32 if spec.dtype == np.int32 else nl.float32)
    held = context.binary('lt', fields['body_finite'], .5)
    blanks, results = {}, {}
    for key, fallback in fallbacks.items():
        tile = fields['new_' + key]
        if isinstance(fallback, str):
            source = fields[fallback]
        else:
            dtype = context.dtypes[tile.slot]
            index = tile.shape[1], dtype, fallback
            if index not in blanks:
                blanks[index] = context.temp(1, tile.shape[1], dtype)
                context.issue('fill', blanks[index], blanks[index], fallback)
            source = blanks[index]
        _issue(context, 'commit', tile, source, held)
        results['next_' + key] = tile
    outputs = tuple(tile.slot for tile in results.values())
    shapes, types, ops = tuple(context.shapes), tuple(context.dtypes), tuple(context.ops)
    count = len(inputs)
    if count > 16:
        raise ValueError(f'{name}: {count} inputs exceed the 16 of a hold leaf')
    context.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(arg0, arg1, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None, arg9=None,
               arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14, arg15)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute_commit(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(name, tuple(inputs), tuple(results), 1, context.instructions, context.slot_bytes,
                        kernel, shapes[:count], tuple(spec.dtype.type for spec in inputs.values()))


def _bridge(name, inputs, emit_tiles):
    context = _conv.Context(1)
    fields = {}
    for port, spec in inputs.items():
        rows, *tail = spec.shape or (1,)
        fields[port] = context.temp(rows, prod(tail), nl.int32 if spec.dtype == np.int32 else nl.float32)
    results = emit_tiles(context, fields)
    outputs = tuple(tile.slot for tile in results.values())
    shapes, types, ops = tuple(context.shapes), tuple(context.dtypes), tuple(context.ops)
    count = len(inputs)
    context.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3=None, arg4=None, arg5=None, arg6=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(name, tuple(inputs), tuple(results), 1, context.instructions, context.slot_bytes,
                        kernel, shapes[:count], tuple(spec.dtype.type for spec in inputs.values()))


def _trace(specs, index):
    shapes = tuple((128, prod(spec.shape)) for spec in specs.values())
    types = tuple(nl.int32 if spec.dtype == np.int32 else nl.float32 for spec in specs.values())
    previous = tuple((128, width * index) for _, width in shapes) if index else ()
    names = tuple(specs)
    reads = names + (tuple('old_' + name for name in names) if index else ())

    @nki.jit
    def append(new0, new1, new2, new3, new4, new5, new6, new7, new8, new9, new10, new11, new12,
               old0=None, old1=None, old2=None, old3=None, old4=None, old5=None, old6=None, old7=None,
               old8=None, old9=None, old10=None, old11=None, old12=None):
        new = (new0, new1, new2, new3, new4, new5, new6, new7, new8, new9, new10, new11, new12)
        old = (old0, old1, old2, old3, old4, old5, old6, old7, old8, old9, old10, old11, old12)
        results = []
        for slot, shape in enumerate(shapes):
            width = shape[1]
            tile = nl.ndarray((128, (index + 1) * width), dtype=types[slot], buffer=nl.sbuf)
            if index:
                nisa.dma_copy(dst=tile[:, :index * width], src=old[slot])
            nisa.dma_copy(dst=tile[:, index * width:], src=new[slot])
            target = nl.ndarray((128, (index + 1) * width), dtype=types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=tile)
            results.append(target)
        return tuple(results)

    sizes = sum(width for _, width in shapes) * (index + 1) * 4
    counts = dict(_conv.Context(1).instructions)
    counts['DMA'] = len(reads) + len(names)
    dtypes = tuple(spec.dtype.type for spec in specs.values())
    return _conv.Kernel('fem_rigid_trace', reads, tuple('next_' + name for name in names), 1, counts, sizes,
                        append, shapes + previous, dtypes * (2 if index else 1))


def frame(model, mesh, links, durations, history, group):
    """Bind one held rigid snapshot, a typed material plan and one settlement into ``qfrc_coupling``.

    An environment whose body pose (``xipos``, ``xquat``, ``cvel``, ``subtree_com``, ``cdof``) holds a NaN or an
    Inf is held, as the host step holds it: it keeps its FEM motion and material history, its link traces show no
    exchange (``link_active_id`` -1, zero vectors), its ``substep_position`` repeats its position, and its impulses
    and ``qfrc_coupling`` are zero. Its other material outputs (strains, stresses, forces) are left as the step
    computed them. ``fem_frame`` advances in every row.
    """
    if group != 1:
        raise ValueError('resident FEM requires G=1')
    child = build(mesh, links, len(durations), history=history)
    vector = resident.Tensor((model.nbody, 3))
    generalized = resident.Tensor((model.nv,))
    counter = resident.Tensor((), np.int32)
    inputs = dict(xipos=vector, subtree_com=vector, cvel=resident.Tensor((model.nbody, 6)),
                  cdof=resident.Tensor((model.nv, 6)), fem_frame=counter, xquat=child.inputs['xquat'])
    values, steps, outputs = {}, [], {}

    def snapshot(context, fields):
        omega = context.binary('copy', fields['cvel'].cols(0, 3))
        roots = _conv.gather_static(context, fields['subtree_com'], model.body_rootid)
        radius = context.binary('sub', fields['xipos'], roots)
        velocity = context.binary('add', fields['cvel'].cols(3, 3), _math.emit_cross(context, omega, radius))
        result = dict(omega=omega, body_velocity=velocity)
        for index, duration in enumerate(durations):
            tile = result[f'dt_{index}'] = context.temp(mesh.nnode, 1)
            context.issue('fill', tile, tile, float(duration))
        result['body_finite'] = _finite.finite_all(context, [fields[name] for name in _POSE])
        return result

    def leaf(label, kernel, reads, writes):
        specs = inputs | values
        auxiliary = {port: specs[key] for port, key in (reads | writes).items()
                     if port not in resident._fields(model)}
        steps.append(resident.Stage(label, kernel, reads, writes, model, auxiliary))

    held = {name: inputs[name] for name in _POSE}
    prepare = _bridge('fem_rigid_snapshot', held, snapshot)
    values.update({name: child.inputs.get(name, _FLAG) for name in prepare.writes})
    leaf('snapshot', prepare, {name: name for name in held}, {name: name for name in prepare.writes})
    incoming = {}
    for port, spec in child.inputs.items():
        key = 'active' if port.startswith('active_') else 'xipos' if port == 'xpos' else port
        incoming[port] = key
        if key not in values:
            inputs[key] = spec
    material = fem.HISTORY_BINDING.writes + ('total_force',) if history else fem.BINDING.writes
    exports = {name: child.outputs[name] for name in (*material, 'body_impulse', 'angular_impulse')}
    exports['support_impulse'] = child.outputs['body_reaction_impulse']
    exports['support_angular_impulse'] = child.outputs['torque_reaction_impulse']
    samples = []
    for index in range(len(durations)):
        sample = {'link_' + name: f'exchange_{index}_{name}' for name in exchange.BINDING.writes}
        sample['substep_position'] = f'commit_{index}_position'
        for key in sample.values():
            if key not in exports.values():
                exports[key] = key
            child.workspace.pop(key, None)
        samples.append(sample)
    outgoing = {port: 'result_' + key for port, key in exports.items()}
    values.update({outgoing[port]: child.values[key] for port, key in exports.items()})
    nested = resident.Plan(child.inputs, child.values, child.steps, exports, child.workspace)
    steps.append(resident.Stage('material', nested, incoming, outgoing))
    outputs.update({port: key for port, key in outgoing.items() if port != exports[port]})
    for index, sample in enumerate(samples):
        reads = {name: 'result_' + key for name, key in sample.items()}
        specs = {name: values[key] for name, key in reads.items()}
        if index:
            reads.update({'old_' + name: outputs[name] for name in sample})
        writes = {}
        for name, spec in specs.items():
            key = outputs[name] = writes['next_' + name] = f'trace_{index}_{name}'
            values[key] = resident.Tensor((index + 1, *spec.shape), spec.dtype)
        leaf(f'trace_{index}', _trace(specs, index), reads, writes)

    # A row whose body pose is not finite is held, as the host step holds it on cpu and simulator: it keeps its FEM
    # motion (and material history), its link traces show no exchange, its substep positions repeat its position,
    # and its impulses (so its load on the bodies) are zero.
    kept = tuple(name for name in (*fem.MOTION, *(fem.HISTORY if history else ())) if name in inputs)
    zero = {('link_' + spec.name): spec.zero for spec in exchange.WRITES if 'link_' + spec.name in outputs}
    groups = (
        ('hold_state', {**{name: 'old_' + name for name in kept}, **dict.fromkeys(_SETTLED, 0.)}, {}),
        ('hold_nodes', {name: zero.get(name, 'old_position') for name in _NODE_TRACES if name in outputs},
         {'old_position': (1, prod(inputs['position'].shape))}),
        ('hold_links', {name: value for name, value in zero.items() if name not in _NODE_TRACES}, {}),
    )
    for label, fallbacks, layouts in groups:
        if not fallbacks:
            continue
        reads = {'body_finite': 'body_finite', **{'new_' + name: outputs[name] for name in fallbacks}}
        reads.update({port: port.removeprefix('old_') for port in fallbacks.values() if isinstance(port, str)})
        specs = inputs | values
        writes = {}
        for name in fallbacks:
            key = writes['next_' + name] = 'held_' + name
            values[key] = specs[outputs[name]]
        target = _hold('fem_rigid_' + label, {port: specs[key] for port, key in reads.items()}, fallbacks, layouts)
        leaf(label, target, reads, writes)
        outputs.update({name: 'held_' + name for name in fallbacks})

    def settle(context, fields):
        impulse = _math.emit_apply_ft(context, model, fields['cdof'], fields['subtree_com'],
                                      fields['body_impulse'], fields['angular_impulse'], fields['xipos'],
                                      range(model.nbody))
        scaled = context.binary('scale', impulse, float(1 / model.opt.timestep))
        # a diverged environment (a non-finite load on any degree of freedom) puts no load on its bodies
        load = context.select(context.binary('mul_rows', context.binary('fill', scaled, 1.),
                                             _finite.finite_rows(context, scaled)), scaled, 0.)
        number = context.temp(1, 1, nl.int32)
        context.issue('offset', number, fields['fem_frame'], 1)
        return dict(qfrc_coupling=load, fem_frame=number)

    reads = {name: name for name in ('cdof', 'subtree_com', 'xipos', 'fem_frame')}
    reads.update({name: outputs[name] for name in ('body_impulse', 'angular_impulse')})
    specs = inputs | values
    project = _bridge('fem_rigid_settle', {name: specs[key] for name, key in reads.items()}, settle)
    writes = {name: 'final_' + name for name in project.writes}
    values.update({key: counter if port == 'fem_frame' else generalized for port, key in writes.items()})
    leaf('settle', project, reads, writes)
    outputs.update(writes)
    return resident.Plan(inputs, values, tuple(steps), outputs)
