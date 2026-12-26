"""Compliant material-to-body attachments, with a replayable NKI sweep."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment.static import BINDING as BINDING
from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment.static import RigidAttachment as RigidAttachment
from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment.static import Spec as Spec
from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment.static import bind as bind
from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment.static import _MASKS, _STATE, _TRACE, _layouts


def _where(cx, mask, value, default=0.):
    result = cx.binary('copy', default) if isinstance(default, _conv.Tile) else cx.binary('fill', value, default)
    for col in range(value.shape[1]):
        cx.issue('copy_if', result.cols(col), value.cols(col), mask)
    return result


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _nonzero(cx, value):
    total = cx.temp(value.shape[0], 1)
    cx.issue('sum_cols', total, cx.binary('abs', value))
    return _positive(cx, total)


def _initialize(cx, spec):
    source = cx.fields
    dynamic = cx.select(source['valid'], _positive(cx, source['inv_mass']), 0.)
    moving = cx.select(source['body_valid'], _positive(cx, source['body_inv_mass']), 0.)
    spinning = cx.select(source['body_valid'], _nonzero(cx, source['inv_inertia']), 0.)
    points = _where(cx, dynamic, source['predicted_position'], _where(cx, source['valid'], source['position']))
    center = _where(cx, moving, source['predicted_xpos'], source['xpos'])
    quat = _where(cx, spinning, source['predicted_xquat'], source['xquat'])
    multiplier = cx.temp(source['compliance'].shape[0], 3)
    cx.issue('fill', multiplier, multiplier, 0.)
    active = cx.binary('fill', source['compliance'], 0.)
    for row, nodes in enumerate(spec.bindings):
        enabled = active.rows(row, 1)
        cx.issue('fill', enabled, enabled, 1.)
        for mask in (source['constraint_valid'].rows(row, 1), source['body_valid'].rows(spec.body_id[row], 1),
                     *(source['valid'].rows(node, 1) for node in nodes)):
            cx.issue('copy', enabled, cx.select(mask, enabled, 0.))
    alpha = emit_div(cx, cx.select(active, source['compliance'], 0.),
                     cx.binary('mul_rows', cx.binary('fill', active, 1.), cx.binary('mul', source['timestep'])))
    return points, center, quat, multiplier, dynamic, moving, spinning, active, alpha


def _anchors(cx, spec, row):
    source = cx.fields
    body = spec.body_id[row]
    mask = source['active'].rows(row, 1)
    weight = _where(cx, mask, source['weights'].rows(row, 1))
    local = _where(cx, mask, source['local_anchor'].rows(row, 1))
    arm = _math.emit_rotate(cx, local, source['quat'].rows(body, 1))
    rigid = cx.binary('add', source['center'].rows(body, 1), arm)
    material = cx.binary('fill', arm, 0.)
    for col, node in enumerate(spec.bindings[row]):
        term = _math._scale(cx, weight.cols(col), source['points'].rows(node, 1))
        cx.issue('add', material, material, term)
    return weight, arm, _where(cx, mask, material), _where(cx, mask, rigid)


def _response(cx, quat, inertia, arm, linear):
    frame = _math.emit_quat_to_mat(cx, quat)
    world = _math.emit_mat_mat(cx, _math.emit_mat_mat(cx, frame, inertia), _math.emit_mat_t(cx, frame))
    skew = cx.temp(1, 9)
    cx.issue('fill', skew, skew, 0.)
    for axis in range(3):
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        cx.issue('neg', skew.cols(3 * axis + head), arm.cols(tail))
        cx.issue('copy', skew.cols(3 * axis + tail), arm.cols(head))
    matrix = _math.emit_mat_mat(cx, _math.emit_mat_mat(cx, skew, world), _math.emit_mat_t(cx, skew))
    for axis in range(3):
        diagonal = matrix.cols(4 * axis)
        cx.issue('add', diagonal, diagonal, linear)
    return matrix, world


def _solve(cx, matrix, linear, alpha, rhs):
    eligible = cx.binary('mul', _nonzero(cx, matrix), _positive(cx, cx.binary('add', linear, alpha)))
    system, solution = cx.temp(3, 3), cx.temp(3, 1)
    for axis in range(3):
        row = system.rows(axis, 1)
        cx.issue('copy', row, _where(cx, eligible, matrix.cols(3 * axis, 3)))
        diagonal = cx.binary('add', matrix.cols(4 * axis), alpha)
        cx.issue('copy', row.cols(axis), cx.select(eligible, diagonal, 1.))
        cx.issue('copy', solution.rows(axis, 1), rhs.cols(axis))
    inverse, failed = _chol.emit_factor(cx, system)
    _chol.emit_solve(cx, system, inverse, solution)
    solved = cx.select(failed, cx.binary('fill', eligible, 0.), eligible)
    delta = _math._join(cx, *(solution.rows(axis, 1) for axis in range(3)))
    return solved, _where(cx, solved, delta)


def _commit(cx, target, shift, mask):
    updated = cx.binary('add', target, shift)
    for axis in range(3):
        cx.issue('copy_if', target.cols(axis), updated.cols(axis), mask)


def _project(cx, spec, row, trace):
    source = cx.fields
    body = spec.body_id[row]
    quat = source['quat'].rows(body, 1)
    mass = source['body_inv_mass'].rows(body, 1)
    active = source['active'].rows(row, 1)
    weight, arm, material, rigid = _anchors(cx, spec, row)
    mobility = [cx.binary('mul', weight.cols(col), source['inv_mass'].rows(node, 1))
                for col, node in enumerate(spec.bindings[row])]
    linear = cx.temp(1, 1)
    cx.issue('sum_cols', linear, cx.binary('mul', weight, _math._join(cx, *mobility)))
    cx.issue('add', linear, linear, mass)
    matrix, world = _response(cx, quat, source['inv_inertia'].rows(body, 1), arm, linear)
    matrix = _where(cx, active, matrix)
    total = source['multiplier'].rows(row, 1)
    alpha = source['alpha'].rows(row, 1)
    rhs = cx.binary('sub', cx.binary('sub', rigid, material), _math._scale(cx, alpha, total))
    solved, delta = _solve(cx, matrix, linear, alpha, rhs)
    cx.issue('add', total, total, delta)
    move = _where(cx, active, _math._scale(cx, cx.binary('neg', mass), delta))
    spin = _where(cx, solved, _math.emit_mat_vec(cx, world, _math.emit_cross(cx, delta, arm)))
    for col, node in enumerate(spec.bindings[row]):
        shift = _where(cx, solved, _math._scale(cx, mobility[col], delta))
        cx.issue('copy', trace['correction'].rows(row, 1).cols(3 * col, 3), shift)
        _commit(cx, source['points'].rows(node, 1), shift, cx.binary('mul', solved, _positive(cx, mobility[col])))
    _commit(cx, source['center'].rows(body, 1), move, cx.binary('mul', solved, _positive(cx, mass)))
    axis, angle = emit_normalize3(cx, spin)
    increment = _math.emit_axis_angle_to_quat(cx, axis, angle)
    updated = _math._normalize_quat(cx, _math.emit_quat_mul(cx, increment, quat))
    turn = _positive(cx, angle)
    for col in range(4):
        cx.issue('copy_if', quat.cols(col), updated.cols(col), turn)
    for name, value in (('response', matrix), ('delta_multiplier', delta), ('translation', move), ('rotation', spin)):
        cx.issue('copy', trace[name].rows(row, 1), value)
    cx.issue('le', trace['no_response'].rows(row, 1), solved, 0.)


def emit(cx, spec):
    """Commit a sweep in binding order, reusing row scratch after each commit."""
    trace = {name: cx.temp(len(spec.bindings), width, nl.int32 if name == 'no_response' else nl.float32)
             for name, width in zip(_TRACE, (9, 3, 3 * spec.width, 3, 3, 1), strict=True)}
    keep = set(range(len(cx.shapes))) - cx.free
    for row in range(len(spec.bindings)):
        _project(cx, spec, row, trace)
        for slot in set(range(len(cx.shapes))) - keep - cx.free:
            cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))
    return (*(cx.fields[name] for name in _STATE), *trace.values())


def _recover(cx, spec):
    source = cx.fields
    inverse = emit_recip(cx, source['timestep'])

    def speed(displacement, mask):
        return _where(cx, source[mask], _math._scale(cx, cx.binary('mul_rows',
                      cx.binary('fill', source[mask], 1.), inverse), displacement))

    velocity = speed(cx.binary('sub', source['points'], source['position']), 'dynamic')
    body_velocity = speed(cx.binary('sub', source['center'], source['xpos']), 'moving')
    relative = _math.emit_quat_mul(cx, source['quat'], _math.emit_quat_inv(cx, source['xquat']))
    shortest = _where(cx, cx.binary('lt', relative.cols(0), 0.), cx.binary('neg', relative), relative)
    axis, sine = emit_normalize3(cx, shortest.cols(1, 3))
    angle = cx.binary('scale', emit_atan2(cx, sine, shortest.cols(0)), 2.)
    omega = speed(_math._scale(cx, angle, axis), 'spinning')
    material, rigid = (cx.binary('fill', source['local_anchor'], 0.) for _ in range(2))
    for row in range(len(spec.bindings)):
        _, _, point, anchor = _anchors(cx, spec, row)
        cx.issue('copy', material.rows(row, 1), point)
        cx.issue('copy', rigid.rows(row, 1), anchor)
    return velocity, body_velocity, omega, material, rigid


def _leaf(spec, group, stage):
    if stage == 'initialize':
        reads = (*BINDING.reads[:12], 'compliance', 'constraint_valid')
        writes = (*_STATE, 'dynamic', 'moving', 'spinning', 'active', 'alpha')
        emitter = _initialize
    elif stage == 'sweep':
        reads = (*_STATE, 'inv_mass', 'body_inv_mass', 'inv_inertia', 'weights', 'local_anchor', 'active', 'alpha')
        writes = (*_STATE, *_TRACE)
        emitter = emit
    else:
        reads = ('timestep', 'position', 'xpos', 'xquat', 'points', 'center', 'quat', 'dynamic', 'moving', 'spinning',
                 'weights', 'local_anchor', 'active')
        writes = ('velocity', 'body_velocity', 'omega', 'material_anchor', 'rigid_anchor')
        emitter = _recover
    cx = _conv.Context(group)
    layouts = _layouts(spec)
    for name in reads:
        cx.fields[name] = cx.temp(*layouts[name], nl.int32 if name in _MASKS else nl.float32)
    outputs = tuple(tile.slot for tile in emitter(cx, spec))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(reads) + len(outputs)

    def execute(inputs):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=value)
        _chol.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    @nki.jit
    def initialize(timestep, position, predicted_position, inv_mass, valid, xpos, xquat, predicted_xpos,
                   predicted_xquat, body_inv_mass, inv_inertia, body_valid, compliance, constraint_valid):
        return execute((timestep, position, predicted_position, inv_mass, valid, xpos, xquat, predicted_xpos,
                        predicted_xquat, body_inv_mass, inv_inertia, body_valid, compliance, constraint_valid))

    @nki.jit
    def sweep(points, center, quat, multiplier, inv_mass, body_inv_mass, inv_inertia, weights, local_anchor,
              active, alpha):
        return execute((points, center, quat, multiplier, inv_mass, body_inv_mass, inv_inertia, weights, local_anchor,
                        active, alpha))

    @nki.jit
    def recover(timestep, position, xpos, xquat, points, center, quat, dynamic, moving, spinning, weights,
                local_anchor, active):
        return execute((timestep, position, xpos, xquat, points, center, quat, dynamic, moving, spinning, weights,
                        local_anchor, active))

    function = {'initialize': initialize, 'sweep': sweep, 'recover': recover}[stage]
    types = tuple(np.int32 if name in _MASKS else np.float32 for name in reads)
    return _conv.Kernel(f'{BINDING.segment}_{stage}', reads, writes, group, cx.instructions, cx.slot_bytes,
                        function, shapes[:len(reads)], types)


def build(m, G=1):
    initialize = _leaf(m, G, 'initialize')
    sweep = _leaf(m, G, 'sweep') if m.iterations and m.bindings else None
    recover = _leaf(m, G, 'recover')
    links = len(m.bindings)

    def run(data, launch):
        batches = []
        for start in range(0, data.nenv, 128 * G):
            indices = np.arange(start, start + 128 * G)
            indices[indices >= data.nenv] = 0
            slots = {name: np.ascontiguousarray(getattr(data, name)[indices], dtype=dtype).reshape(shape)
                     for name, shape, dtype in zip(initialize.reads, initialize.shapes, initialize.dtypes, strict=True)}
            for name, width in (('weights', m.width), ('local_anchor', 3)):
                slots[name] = np.ascontiguousarray(getattr(data, name)[indices]).reshape(128, G, max(1, links), width)

            def dispatch(leaf, slots=slots):
                result = launch(leaf, *(slots[name] for name in leaf.reads))
                slots.update(zip(leaf.writes, result, strict=True))

            dispatch(initialize)
            history = []
            if sweep is not None:
                for _ in range(m.iterations):
                    dispatch(sweep)
                    history.append(tuple(slots[name] for name in _TRACE))
            dispatch(recover)
            slots.update(position=slots['points'], xpos=slots['center'], xquat=slots['quat'])
            for name in ('material_anchor', 'rigid_anchor', 'multiplier'):
                slots[name] = slots[name][:, :, :links]
            tails = ((3, 3), (3,), (m.width, 3), (3,), (3,), ())
            for index, (name, tail) in enumerate(zip(_TRACE, tails, strict=True)):
                shape = (128, G, m.iterations, links, *tail)
                if history:
                    slots[name] = np.stack([step[index] for step in history], axis=2).reshape(shape)
                else:
                    slots[name] = np.empty(shape, np.int32 if name == 'no_response' else np.float32)
            slots['no_response'] = slots['no_response'].astype(bool)
            batches.append(tuple(slots[name].reshape(128 * G, *slots[name].shape[2:]) for name in BINDING.writes))
        return RigidAttachment(*(np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True)))

    return _conv.LocalPlan(run)


def pbd_rigid_attachment(*args, **kwargs):
    spec, data = bind(*args, **kwargs)
    return _conv.run_segment(spec, data, BINDING.segment)[0]
