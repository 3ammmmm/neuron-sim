"""G=1 child plan: advance a packed cable snapshot, then settle its links once."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.cable.core import cable_resident, cable_step_entry
from neuron_sim.cable.core import cable_step_state
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as exchange
from neuron_sim.coupling.cable_rigid.cable_rigid_ports import FORCES, HISTORY, IMPULSES
from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor
from neuron_sim.solver.tgs.tgs_resident_plan import _leaf
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cable_rigid_resident",
    summary="Resident child plan that advances a packed cable snapshot, then settles its rigid links once.",
    reference=(),
    kernel=("build", "BINDING", "emit", "public_plan", "build_resident"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

_STEP = cable_step_entry.BINDING
_LINK = exchange.BINDING
_EXTERNAL = tuple(name for name in _LINK.reads[6:] if name not in ('dt', 'arc_frame'))
_GRID = ('cable_id', 'reverse', 'node_id', 'arc', 'position', 'velocity')
_STATE = ('old_ids', 'old', 'controls', 'diagnostics', 'length', 'segment_tension', 'reaction')
_RESULT = tuple(name for name in _LINK.writes if name not in IMPULSES)
BINDING = Binding('cable_rigid_resident', _STEP.reads + _EXTERNAL, _STATE + _GRID + _RESULT)


def _decode(cx, digits):
    upper, result = (cx.temp(digits.shape[0], 1, nl.int32) for _ in range(2))
    cx.ops.append(('shift', upper.ref(), digits.cols(1).ref(), 21))
    cx.ops.append(('join', result.ref(), upper.ref(), digits.cols(0).ref()))
    cx.instructions['Vector'] += 2
    return result


def emit(cx, cables, nodes, bodies):
    """Decode cable_resident's signed 21-bit limbs in cable_rigid_exchange's int32 identity domain."""
    fields = cx.fields
    ids, state, out = (fields[name] for name in ('new_ids', 'restored', 'diagnostics'))
    first = cx.temp(cables, 4, nl.int32)
    for cable in range(cables):
        cx.issue('copy', first.rows(cable, 1), ids.rows(cable * nodes, 1).cols(0, 4))
    fields.update(old_ids=ids, cable_id=_decode(cx, first), node_id=_decode(cx, ids.cols(4, 3)))
    fields['reverse'] = cx.temp(cables, 1, nl.int32)
    cx.issue('copy', fields['reverse'], first.cols(3))
    for name, start, width in (('arc', 0, 1), ('position', 1, 3), ('velocity', 4, 3)):
        fields[name] = cx.binary('copy', state.cols(start, width))
    fields['dt'] = fields['dt'].rows(0, 1)
    fields['reaction'] = cx.binary('copy', out.cols(6, 3))
    cx.issue('copy', fields['controls'].cols(10), out.cols(9))
    for name, column in (('length', 9), ('segment_tension', 11)):
        fields[name] = cx.temp(cables * (nodes - 1), 1)
        for cable in range(cables):
            cx.issue('copy', fields[name].rows(cable * (nodes - 1), nodes - 1),
                     out.rows(cable * nodes, nodes - 1).cols(column))

    previous = {name: fields[name] for name in HISTORY}
    stale = cx.temp(1, 1, nl.int32)
    cx.ops.append(('stale', stale.ref(), fields['committed'].ref(), fields['frame'].ref()))
    cx.instructions['GpSimd'] += 1
    links = fields['connection_id']
    mask = cx.binary('mul_rows', cx.binary('fill', links, 1.), stale)
    detached = cx.temp(*links.shape, nl.int32)
    cx.issue('fill', detached, detached, -1)
    cx.issue('copy_if', links, detached, mask)
    exchange.emit(cx, cables, nodes, bodies)
    cx.issue('copy_if', fields['committed'], previous['committed'], stale)
    cx.issue('copy_if', fields['history_id'], previous['history_id'], mask)
    for axis in range(3):
        cx.issue('copy_if', fields['history_impulse'].cols(axis), previous['history_impulse'].cols(axis), mask)


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op == 'shift':
            nisa.tensor_scalar(dst=_conv._view(slots, dst), data=_conv._view(slots, left),
                               op0=nl.left_shift, operand0=right, engine=nisa.vector_engine)
        elif op in ('join', 'stale'):
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.bitwise_or if op == 'join' else nl.greater_equal,
                               engine=nisa.vector_engine if op == 'join' else nisa.engine.gpsimd)
        else:
            exchange._execute(slots, ((op, dst, left, right),))


def _settle(cables, nodes, bodies, specs):
    reads = ('new_ids', 'restored', 'diagnostics', 'controls', 'dt') + _EXTERNAL
    writes = tuple(name for name in BINDING.writes if name not in ('old', 'diagnostics'))
    cx = _conv.Context(1)
    types = tuple(specs[name].dtype.type for name in reads)
    for name, dtype in zip(reads, types, strict=True):
        shape = specs[name].shape
        width = shape[-1] if len(shape) >= 2 and name != 'dt' else 1
        rows = prod(shape) // width
        cx.fields[name] = cx.temp(rows, width, nl.int32 if dtype == np.int32 else nl.float32)
    emit(cx, cables, nodes, bodies)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(writes)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def kernel(new_ids, restored, diagnostics, controls, dt, connection_id, target_cable, target_node,
               coordinate, body_id, anchor, rest_length, stiffness, damping, xpos, xquat, body_velocity, omega,
               frame, committed, history_id, history_impulse):
        inputs = (new_ids, restored, diagnostics, controls, dt, connection_id, target_cable, target_node,
                  coordinate, body_id, anchor, rest_length, stiffness, damping, xpos, xquat, body_velocity, omega,
                  frame, committed, history_id, history_impulse)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel('cable_rigid_settle', reads, writes, 1, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(reads)], types)


def build(model, nlink, *, iterations=3, nmaterial=None) -> Plan:
    """Compose under a parent with cable_resident packed inputs and cable_rigid_exchange external ports.

    Carry old_ids/old, HISTORY and (on unchanged grids) controls into the next
    step. Supply new_ids/initial and target lengths on remesh. Frame belongs to
    the target grid. Only FORCES are settlement loads; reaction is diagnostic.
    """
    dims = cable_step_state.dimensions(model)
    cables, nodes, bodies = int(dims.ncable), int(dims.capacity), int(model.nbody)
    if type(nlink) is not int or nlink < 1:
        raise ValueError('expected positive link capacity')
    advance = cable_step_entry.build(model, iterations=iterations, nmaterial=nmaterial)
    grid = (cables, nodes)
    specs = {}
    for name, shape, dtype in zip(advance.reads, advance.shapes, advance.dtypes, strict=True):
        tail = shape[2:] if name in ('keys', 'materials') else (cables, 2, 4) if name == 'supports' else (
            grid if name == 'dt' else (*grid, shape[-1]))
        specs[name] = Tensor(tail, dtype)
    specs.update(restored=specs['old'], diagnostics=specs['old'], length=Tensor((cables, nodes - 1)),
                 segment_tension=Tensor((cables, nodes - 1)), reaction=Tensor((*grid, 3)))
    for name, shape in zip(_LINK.reads, exchange._shapes(cables, nodes, nlink, bodies), strict=True):
        if name not in ('dt', 'arc_frame'):
            specs[name] = Tensor(shape, np.int32 if name in exchange._INT or name == 'reverse' else np.float32)
    for name in _RESULT:
        if name in HISTORY:
            continue
        if name in FORCES:
            specs[name] = specs['position' if name == 'node_force' else 'xpos']
        elif name in ('point', 'point_velocity', 'anchor_position', 'anchor_velocity', 'point_force'):
            specs[name] = specs['anchor']
        else:
            specs[name] = Tensor((nlink,), np.int32 if name in exchange._INT or name == 'active' else np.float32)
    settle = _settle(cables, nodes, bodies, specs)
    outputs = {name: 'next_' + name for name in BINDING.writes}
    current = {'restored': outputs['old'], 'diagnostics': outputs['diagnostics']}

    def stage(name, kernel, targets):
        inputs = {port: current.get(port, port) for port in kernel.reads}
        aux = {port: specs[port] for port in (*inputs, *targets) if port not in ('xpos', 'xquat')}
        return Stage(name, kernel, inputs, targets, auxiliary=aux)

    steps = (stage('advance', advance, current), stage('settle', settle, {key: outputs[key] for key in settle.writes}))
    return Plan({name: specs[name] for name in BINDING.reads},
                {value: specs[name] for name, value in outputs.items()}, steps, outputs)


def _motion(cx, data):
    center = _conv.gather_static(cx, data.subtree_com, cx.model.body_rootid)
    arm = cx.binary('sub', data.xipos, center)
    omega = cx.binary('copy', data.cvel.cols(0, 3))
    speed = cx.binary('add', data.cvel.cols(3, 3), _math.emit_cross(cx, omega, arm))
    frame = cx.temp(1, 1, nl.int32)
    cx.issue('fill', frame, frame, 1)
    cx.issue('add', frame, data.committed, frame)
    links = data.history_id.shape[0]
    claimed = cx.temp(links, 1, nl.int32)
    cx.issue('fill', claimed, claimed, -1)
    mismatch = cx.temp(1, 1, nl.int32)
    one = cx.binary('fill', frame, 1.)
    zero = cx.binary('fill', frame, 0.)
    for old in range(links):
        for current in range(links):
            match = cx.binary('copy', one)
            for previous, wanted in ((data.history_id, data.connection_id), (data.history_node, data.target_node)):
                cx.issue('sub', mismatch, previous.rows(old, 1), wanted.rows(current, 1))
                cx.issue('copy_if', match, zero, mismatch)
            cx.issue('copy_if', claimed.rows(old, 1), data.history_id.rows(old, 1), match)
            cx.release(match)
    return dict(body_velocity=speed, omega=omega, frame=frame, arm=arm, claimed=claimed,
                history_node=data.target_node)


def _apply(cx, data):
    model = cx.model
    moment = cx.binary('add', data.body_torque, _math.emit_cross(cx, data.arm, data.body_force))
    load = cx.temp(model.nv, 1)
    cx.issue('fill', load, load, 0.)
    for body, path in enumerate(body_dof_mask(model)):
        for dof in np.flatnonzero(path):
            axis = data.cdof.rows(int(dof), 1)
            angular = cx.binary('mul', moment.rows(body, 1), axis.cols(0, 3))
            linear = cx.binary('mul', data.body_force.rows(body, 1), axis.cols(3, 3))
            work = cx.temp(1, 1)
            cx.issue('sum_cols', work, cx.binary('add', angular, linear))
            row = load.rows(int(dof), 1)
            cx.issue('add', row, row, work)
    state = cx.binary('copy', data.restored)
    for node in range(state.shape[1] // 15):
        free = cx.binary('lt', data.new_ids.cols(8 * node + 7), 1)
        weight = cx.binary('mul', free, data.controls.cols(14 * node))
        for axis in range(3):
            impulse = cx.binary('scale', data.node_force.cols(3 * node + axis), float(model.opt.timestep))
            velocity = state.cols(15 * node + 4 + axis)
            cx.issue('add', velocity, velocity, cx.binary('mul', weight, impulse))
    return dict(qfrc_coupling=load, kicked=state)


def public_plan(model, links):
    child = build(model, links)
    dims = cable_step_state.dimensions(model)
    handoff = cable_resident._handoff(int(dims.ncable), int(dims.capacity))
    specs = child.inputs | {name: child.values[value] for name, value in child.outputs.items()}
    specs.update(restored=specs['old'], kicked=specs['old'], arm=specs['xpos'],
                 history_node=specs['target_node'], claimed=specs['history_id'])
    rigid = ('cvel', 'subtree_com', 'xipos', 'xquat', 'cdof')
    generated = ('frame', 'body_velocity', 'omega', 'xpos', 'old')
    inputs = {name: name for name in rigid}
    inputs.update({'cable_' + name: specs[name] for name in (*child.inputs, 'restored', 'diagnostics', 'history_node')
                   if name not in generated + rigid})
    values, steps = {}, []

    def leaf(kernel, sources, targets):
        aux = {port: specs[port] for port in (*kernel.reads, *kernel.writes)
               if port not in rigid + ('qfrc_coupling',)}
        steps.append(Stage(kernel.segment, kernel, sources, targets, auxiliary=aux))
        values.update({version: aux.get(port, port) for port, version in targets.items()})

    leaf(handoff, {name: 'cable_' + name for name in handoff.reads},
         dict(controls='effective', old_ids='identity_copy', masks='next_masks'))
    ledger = ('committed', 'history_id', 'history_node', 'connection_id', 'target_node')
    motion = _leaf(model, 'cable_rigid_motion', ('cvel', 'subtree_com', 'xipos', *ledger),
                   _motion, {name: specs[name] for name in ledger})
    leaf(motion, {name: name if name in rigid else 'cable_' + name for name in motion.reads},
         {name: name for name in motion.writes})
    sources = {name: name if name in rigid + motion.writes else 'cable_' + name for name in child.inputs}
    sources.update(old='cable_restored', xpos='xipos', controls='effective', history_id='claimed')
    steps.append(Stage('exchange', child, sources, child.outputs))
    values.update(child.values)
    reads = ('cdof', 'arm', 'body_force', 'body_torque', 'node_force', 'restored', 'new_ids', 'controls')
    apply = _leaf(model, 'cable_rigid_apply', reads, _apply, {name: specs[name] for name in reads[1:]})
    leaf(apply, dict(cdof='cdof', arm='arm', body_force='next_body_force', body_torque='next_body_torque',
                     node_force='next_node_force', restored='next_old', new_ids='cable_new_ids', controls='effective'),
         dict(qfrc_coupling='load', kicked='kicked'))
    outputs = {'cable_' + name: value for name, value in child.outputs.items()
               if name not in ('old', 'controls', 'velocity')}
    outputs.update(cable_restored='kicked', cable_masks='next_masks', cable_history_node='history_node',
                   qfrc_coupling='load')
    return Plan(inputs, values, tuple(steps), outputs)


def _refuse_com_pass(model):
    """Refuse the resident link next to a centre-of-mass pass.

    The resident exchange places each mount from ``xipos`` and an anchor measured from the model's centre of
    mass, so a drawn or overridden centre of mass would move every tie point off its body. The host step
    (cpu and simulator) follows the record instead.
    """
    from neuron_sim.errors import UnsupportedSettingError
    from neuron_sim.runtime import plan

    if any(isinstance(item, plan.StepExtension) and item.phase == 'replace_com_pos'
           for item in plan.declarations(model)):
        raise UnsupportedSettingError(
            'coupling Options.links: the cable-rigid link on device "trainium" places its mounts from the model\'s '
            'centre of mass; it cannot run with per-environment body records (any ns.randomize.Options, which '
            'declares them even with material ranges only, or ns.rigid.Options(body_override=True)); use device '
            '"cpu" or "simulator"')


def build_resident(model, G=1):
    if G != 1:
        raise ValueError('resident cable coupling requires G=1')
    _refuse_com_pass(model)
    return public_plan(model, model.stat['cable_rigid.links'])
