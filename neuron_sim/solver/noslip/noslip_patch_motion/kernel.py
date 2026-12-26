"""Load-weighted rigid slip and sequential two-body patch response."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('noslip_patch_motion',
                  ('cvel', 'xipos', 'inv_mass', 'inv_inertia', 'body_id', 'pos', 'frame', 'valid',
                   'patch_id', 'normal_impulse', 'friction', 'used'), ('motion', 'impulse', 'cvel'))


def _sum(cx, values):
    result = cx.binary('copy', values.rows(0, 1))
    for index in range(1, values.shape[0]):
        cx.issue('add', result, result, values.rows(index, 1))
    return result


def _repeat(cx, value, count):
    result = cx.temp(count, value.shape[1])
    for index in range(count):
        cx.issue('copy', result.rows(index, 1), value)
    return result


def _write(cx, target, value, mask):
    for column in range(target.shape[1]):
        cx.issue('copy_if', target.cols(column), value.cols(column), mask)


def _first(cx, values, mask):
    result = cx.temp(1, values.shape[1])
    cx.issue('fill', result, result, 0.)
    for index in reversed(range(values.shape[0])):
        _write(cx, result, values.rows(index, 1), mask.rows(index, 1))
    return result


def _keys(cx, body_id, patch_id, valid, load):
    first = cx.binary('copy', body_id.cols(0))
    second = cx.binary('copy', body_id.cols(1))
    reverse = cx.binary('greater', first, second)
    low = cx.select(reverse, second, first)
    high = cx.select(reverse, first, second)
    active = cx.binary('greater', high, low)
    for condition in (cx.binary('copy', valid), cx.binary('ge', patch_id, 0),
                      cx.binary('greater', load, cx.binary('fill', load, 0.))):
        cx.issue('mul', active, active, condition)
    parts = []
    for bits in (0x7fff0000, 0xffff):
        part = cx.temp(*patch_id.shape, nl.int32)
        cx.issue('mask_bits', part, patch_id, bits)
        parts.append(cx.binary('copy', part))
    return active, reverse, (low, high, *parts)


def _next(cx, active, keys):
    """Successive masked minima retain every slot tied on the complete key."""
    members = active
    minima = []
    for key in keys:
        values = cx.select(members, key, 2.**32)
        best = cx.binary('copy', values.rows(0, 1))
        for index in range(1, key.shape[0]):
            candidate = values.rows(index, 1)
            cx.issue('copy_if', best, candidate, cx.binary('greater', best, candidate))
        members = cx.binary('le', cx.binary('sub', values, _repeat(cx, best, key.shape[0])), 0.)
        members = cx.binary('mul', members, active)
        minima.append(best)
    cx.issue('sub', active, active, members)
    return members, minima[:2]


def _body(cx, index, fields):
    masks = []
    for body in range(fields[0].shape[0]):
        difference = cx.binary('offset', index, -float(body))
        masks.append(cx.binary('lt', cx.binary('abs', difference), .5))
    selected = []
    for field in fields:
        result = cx.temp(1, field.shape[1])
        cx.issue('fill', result, result, 0.)
        for body, mask in enumerate(masks):
            _write(cx, result, field.rows(body, 1), mask)
        selected.append(result)
    return masks, selected


def _solve(cx, linear, angular, bodies, spin, radius):
    mass = cx.binary('add', bodies[0][2], bodies[1][2])
    delta = cx.binary('sub', bodies[1][0].cols(3, 3), bodies[0][0].cols(3, 3))
    mobile = cx.binary('greater', mass, cx.binary('fill', mass, 0.))
    matrix, rhs = cx.temp(3, 3), cx.temp(3, 1)
    slip = []
    for row in range(3):
        speed = _math.emit_dot3(cx, linear[row], delta)
        response = []
        for side in (0, 1):
            inertia = bodies[side][3]
            response.append(_math.emit_mat_t_vec(cx, inertia, angular[side][row]))
        for side in (1, 0):
            term = _math.emit_dot3(cx, angular[side][row], bodies[side][0].cols(0, 3))
            cx.issue('add' if side else 'sub', speed, speed, term)
        slip.append(speed)
        cx.issue('neg', rhs.rows(row, 1), speed)
        for col in range(row + 1):
            value = cx.binary('mul', mass, _math.emit_dot3(cx, linear[row], linear[col]))
            for side in range(2):
                cx.issue('add', value, value, _math.emit_dot3(cx, response[side], angular[side][col]))
            if col == row:
                enabled = mobile if row < 2 else cx.binary('mul', mobile, spin)
                value = cx.select(enabled, value, 1.)
            cx.issue('copy', matrix.rows(row, 1).cols(col), value)
            if col != row:
                cx.issue('copy', matrix.rows(col, 1).cols(row), value)
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    apply = cx.binary('mul', mobile, cx.binary('greater', radius, cx.binary('fill', radius, 0.)))
    cx.issue('mul', apply, apply, cx.binary('le', failed, 0.))
    return slip, rhs, apply


def emit(cx, inputs, state, outputs):
    """One iteration, consuming the least remaining patch in each environment."""
    _, com, mass, inertia, _, pos, frame, _, _, load, friction, used = inputs
    motion, impulse, velocity, reductions = outputs
    active, reverse, keys = state
    count = pos.shape[0]
    members, pair = _next(cx, active, keys)
    masks, bodies = zip(*(_body(cx, index, (velocity, com, mass, inertia)) for index in pair), strict=True)
    axes = _first(cx, frame, members)
    normal = axes.cols(0, 3)
    _write(cx, normal, cx.binary('neg', normal), _first(cx, reverse, members))
    points = cx.binary('fill', pos, 0.)
    _write(cx, points, pos, members)
    origin = _first(cx, points, members)
    loads = cx.select(members, load, 0.)
    total = _sum(cx, loads)
    zero = cx.binary('fill', total, 0.)
    weight = cx.binary('mul_rows', loads, emit_recip_or(cx, total, cx.binary('greater', total, zero), 0.))
    offset = cx.binary('sub', points, _repeat(cx, origin, count))
    mean = _sum(cx, _math._scale(cx, weight, offset))
    centered = cx.binary('sub', offset, _repeat(cx, mean, count))
    turn = _math.emit_cross(cx, _repeat(cx, normal, count), centered)
    moment = _sum(cx, cx.binary('mul', weight, _math.emit_dot3(cx, turn, turn)))
    spin = cx.binary('greater', moment, zero)
    rows = [_math._scale(cx, weight, _repeat(cx, axes.cols(col, 3), count)) for col in (3, 6)]
    rows.append(_math._scale(cx, cx.binary('mul_rows', weight, emit_recip_or(cx, moment, spin, 0.)), turn))
    linear = [_sum(cx, row) for row in rows]
    arms = [cx.binary('sub', points, _repeat(cx, body[1], count)) for body in bodies]
    angular = [[_sum(cx, _math.emit_cross(cx, arm, row)) for row in rows] for arm in arms]
    remaining = cx.binary('sub', cx.binary('mul', _first(cx, friction, members), total), _first(cx, used, members))
    radius = cx.select(cx.binary('greater', remaining, zero), remaining, 0.)
    if reductions is not None:
        stats = _math._join(cx, total, cx.binary('add', origin, mean), moment, radius)
        _write(cx, reductions, _repeat(cx, stats, count), members)
    slip, solution, apply = _solve(cx, linear, angular, bodies, spin, radius)
    translation = _math.emit_scale_add(cx, _math._scale(cx, slip[0], axes.cols(3, 3)), slip[1], axes.cols(6, 3))
    _write(cx, motion, _repeat(cx, _math._join(cx, translation, slip[2]), count), members)
    change = cx.binary('fill', pos, 0.)
    for index, row in enumerate(rows):
        scale = _repeat(cx, solution.rows(index, 1), count)
        cx.issue('add', change, change, _math._scale(cx, scale, row))
    norm2 = _sum(cx, _math.emit_dot3(cx, change, change))
    inverse = emit_rsqrt(cx, cx.select(cx.binary('greater', norm2, zero), norm2, 1.))
    clipped = cx.binary('greater', norm2, cx.binary('mul', radius, radius))
    factor = cx.select(clipped, cx.binary('mul', radius, inverse), 1.)
    change = _math._scale(cx, _repeat(cx, cx.select(apply, factor, 0.), count), change)
    signed = cx.binary('copy', change)
    _write(cx, signed, cx.binary('neg', change), reverse)
    _write(cx, impulse, signed, cx.binary('mul_rows', members, apply))
    force = _sum(cx, change)
    for side, (current, _, inverse_mass, tensor) in enumerate(bodies):
        torque = _sum(cx, _math.emit_cross(cx, arms[side], change))
        update = _math._join(cx, _math.emit_mat_vec(cx, tensor, torque), _math._scale(cx, inverse_mass, force))
        result = cx.binary('add' if side else 'sub', current, update)
        moving = cx.binary('mul', apply, cx.binary('greater', inverse_mass, zero))
        for body, mask in enumerate(masks[side]):
            _write(cx, velocity.rows(body, 1), result, cx.binary('mul', moving, mask))


def build(m=None, G=1, *, nbody=None, nslot=1, diagnostics=False):
    """Optionally export per-slot load, centroid xyz, central moment and remaining radius."""
    if nbody is None:
        nbody = m.nbody if m is not None else 2
    if m is not None:
        return m.cache((__name__, G, nbody, nslot, diagnostics),
                       lambda: build(G=G, nbody=nbody, nslot=nslot, diagnostics=diagnostics))
    if min(nbody, nslot) < 1:
        raise ValueError('positive body and slot counts required')
    cx = _conv.Context(G)
    widths = (6, 3, 1, 9, 2, 3, 9, 1, 1, 1, 1, 1)
    inputs = [cx.temp(nbody if index < 4 else nslot, width, nl.int32 if index in (4, 7, 8) else nl.float32)
              for index, width in enumerate(widths)]
    state = _keys(cx, inputs[4], inputs[8], inputs[7], inputs[9])
    outputs = (cx.temp(nslot, 4), cx.temp(nslot, 3), cx.binary('copy', inputs[0]),
               cx.temp(nslot, 6) if diagnostics else None)
    for tile in (outputs[0], outputs[1], outputs[3]):
        if tile is not None:
            cx.issue('fill', tile, tile, 0.)
    setup = tuple(cx.ops)
    before = cx.instructions.copy()
    emit(cx, inputs, state, outputs)
    body_ops = tuple(cx.ops[len(setup):])
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    results = tuple(tile.slot for tile in outputs if tile is not None)
    for engine, initial in before.items():
        cx.instructions[engine] = initial + nslot * (cx.instructions[engine] - initial)
    cx.instructions['DMA'] = len(inputs) + len(results)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition')

    @nki.jit
    def kernel(cvel, xipos, inv_mass, inv_inertia, body_id, pos, frame, valid,
               patch_id, normal_impulse, friction, used):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((cvel, xipos, inv_mass, inv_inertia, body_id, pos, frame, valid,
                                        patch_id, normal_impulse, friction, used)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, setup)

        def step(index):
            _chol.execute_ops(slots, body_ops)

        nl.fori_loop(0, nslot, step, unroll=False)
        out = []
        for index in results:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            out.append(target)
        return tuple(out)

    writes = BINDING.writes + (('reductions',) if diagnostics else ())
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def noslip_patch_motion(cvel, xipos, inv_mass, inv_inertia, body_id, pos, frame, valid,
                        patch_id, normal_impulse, friction, used, *, G=1):
    data = SimpleNamespace(**locals(), nenv=len(cvel))
    if cvel.dtype != np.float32:
        raise TypeError('kernel simulation requires float32')
    if not valid.size:
        return np.zeros((*valid.shape, 4), np.float32), np.zeros_like(pos), cvel.copy()
    kernel = build(G=G, nbody=cvel.shape[1], nslot=valid.shape[1])
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    shapes = ((*valid.shape[1:], 4), pos.shape[1:], cvel.shape[1:])
    return tuple(np.concatenate(parts).reshape(-1, *shape)[:len(cvel)]
                 for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True))
