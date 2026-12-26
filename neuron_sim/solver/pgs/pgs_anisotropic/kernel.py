"""Material contact scan on resident rigid-body tiles.

History ports are the previous live ID, mask, frame and cumulative impulse.
The three traces include warm start at index zero (delta from zero), followed
by each completed sweep. Their row axes flatten (step, slot) or (step, body).
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pgs_anisotropic',
                  ('cvel', 'inv_mass', 'inv_inertia', 'body_id', 'arm', 'normal', 'material', 'contact_id',
                   'valid', 'friction', 'old_id', 'old_valid', 'old_frame', 'old_impulse'),
                  ('source', 'history_id', 'live', 'frame', 'impulse', 'delta', 'velocity'))


def _resident(cx):
    return set(range(len(cx.shapes))) - cx.free


def _release_scratch(cx, resident, *keep):
    for slot in _resident(cx) - resident - {tile.slot for tile in keep}:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _repeat(cx, column, width):
    return _math._join(cx, *([column] * width))


def _masked(cx, mask, data):
    return cx.select(_repeat(cx, mask, data.shape[1]), data, 0.)


def _frame(cx, valid, normal, material):
    resident = _resident(cx)
    unit, length = emit_normalize3(cx, _masked(cx, valid, normal))
    material = _masked(cx, valid, material)
    transverse, size = emit_normalize3(cx, _math.emit_cross(cx, unit, material))
    tangent = _math.emit_cross(cx, transverse, unit)
    use_y = cx.binary('lt', cx.binary('abs', unit.cols(1)), .5)
    candidate = _math._join(cx, cx.binary('fill', use_y, 0.), use_y, cx.binary('le', use_y, 0.))
    along = _math._scale(cx, _math.emit_dot3(cx, unit, candidate), unit)
    fallback, _ = emit_normalize3(cx, cx.binary('sub', candidate, along))
    _, magnitude = emit_normalize3(cx, material)
    resolved = cx.binary('greater', size, cx.binary('scale', magnitude, 16 * float(np.finfo(np.float32).eps)))
    cx.issue('mul', resolved, resolved, cx.binary('greater', size, cx.binary('fill', size, 1e-15)))
    first = cx.select(_repeat(cx, resolved, 3), tangent, fallback)
    frame = _math._join(cx, unit, first, _math.emit_cross(cx, unit, first))
    active = cx.binary('ge', length, 1e-15)
    _release_scratch(cx, resident, frame, active)
    return frame, active


def _positive(cx, value):
    return cx.binary('greater', value, cx.binary('fill', value, 0.))


def _ellipse(cx, trial, load, friction):
    radius = cx.binary('mul', friction, _repeat(cx, load, 2))
    enabled = _positive(cx, radius)
    pair = cx.select(enabled, trial, 0.)
    scaled = cx.binary('mul', pair, emit_recip(cx, cx.select(enabled, radius, 1.)))
    squares = cx.binary('mul', scaled, scaled)
    total = cx.binary('add', squares.cols(0), squares.cols(1))
    factor = emit_rsqrt(cx, cx.select(cx.binary('ge', total, 1.), total, 1.))
    return _math._scale(cx, factor, pair)


def _dot(cx, left, right):
    products = cx.binary('mul', left, right)
    partial = cx.temp(left.shape[0], 1)
    cx.issue('sum_cols', partial, products)
    result = cx.binary('copy', partial.rows(0, 1))
    for body in range(1, left.shape[0]):
        cx.issue('add', result, result, partial.rows(body, 1))
    cx.release(products)
    cx.release(partial)
    return result


def _response(cx, mass, inertia, ids, arms, axes):
    bodies = mass.shape[0]
    signs = cx.temp(bodies, 2)
    for body in range(bodies):
        offset = cx.binary('offset', ids, -float(body))
        cx.issue('lt', signs.rows(body, 1), cx.binary('abs', offset), .5)
    cx.issue('scale', signs.cols(0), signs.cols(0), -1.)
    sign = cx.binary('add', signs.cols(0), signs.cols(1))
    lever = cx.binary('mul_rows', _repeat(cx, signs.cols(0), 3), arms.cols(0, 3))
    other = cx.binary('mul_rows', _repeat(cx, signs.cols(1), 3), arms.cols(3, 3))
    cx.issue('add', lever, lever, other)
    rows = []
    for axis in range(3):
        direction = axes.cols(3 * axis, 3)
        linear = cx.binary('mul_rows', _repeat(cx, sign, 3), direction)
        broadcast = cx.binary('mul_rows', cx.binary('fill', linear, 1.), direction)
        angular = _math.emit_cross(cx, lever, broadcast)
        jac = _math._join(cx, angular, linear)
        response = _math._join(cx, _math.emit_mat_vec(cx, inertia, angular), _math._scale(cx, mass, linear))
        rows.append((jac, response, _dot(cx, jac, response)))
    return rows


def _id_parts(cx, ids):
    halves = (cx.temp(*ids.shape, nl.int32), cx.temp(*ids.shape, nl.int32))
    for part, mask in zip(halves, (0xffff0000, 0xffff), strict=True):
        cx.issue('mask_bits', part, ids, mask)
    return halves


def _seed(cx, ids, live, frame, friction, old_id, old_valid, old_frame, old_impulse):
    count = ids.shape[0]
    world = _math.emit_mat_t_vec(cx, old_frame, old_impulse)
    available = cx.binary('copy', old_valid)
    selected = cx.temp(count, 3)
    source = cx.temp(count, 1, nl.int32)
    cx.issue('fill', source, source, -1)
    cx.issue('fill', selected, selected, 0.)
    index = cx.temp(1, 1, nl.int32)
    parts, previous = _id_parts(cx, ids), _id_parts(cx, old_id)
    resident = _resident(cx)
    for slot in range(count):
        for old in reversed(range(old_id.shape[0])):
            free = available.rows(old, 1)
            match = cx.binary('mul', live.rows(slot, 1), free)
            for left, right in zip(parts, previous, strict=True):
                diff = cx.binary('sub', left.rows(slot, 1), right.rows(old, 1))
                equal = cx.binary('lt', cx.binary('abs', diff), .5)
                cx.issue('mul', match, match, equal)
            cx.issue('sub', free, free, match)
            cx.issue('fill', index, index, old)
            cx.issue('copy_if', source.rows(slot, 1), index, match)
            cx.issue('copy_if', selected.rows(slot, 1), world.rows(old, 1), _repeat(cx, match, 3))
            _release_scratch(cx, resident)
    local = _math.emit_mat_vec(cx, frame, selected)
    load = cx.select(_positive(cx, local.cols(0)), local.cols(0), 0.)
    return source, _math._join(cx, load, _ellipse(cx, local.cols(1, 2), load, friction))


def _change(cx, response, amount):
    return cx.binary('mul_rows', response, _repeat(cx, amount, 6))


def _trial(cx, row, velocity, previous):
    jac, _, inverse = row
    return cx.binary('sub', previous, cx.binary('mul', _dot(cx, jac, velocity), inverse))


def emit(cx, cvel, inv_mass, inv_inertia, body_id, arm, normal, material, contact_id, valid, friction,
         old_id, old_valid, old_frame, old_impulse, iterations):
    borrowed = _resident(cx)
    count, bodies = valid.shape[0], cvel.shape[0]
    frame, active = _frame(cx, valid, normal, material)
    arms = _masked(cx, active, arm)
    rows = []
    for slot in range(count):
        resident = _resident(cx)
        block = _response(cx, inv_mass, inv_inertia, body_id.rows(slot, 1), arms.rows(slot, 1), frame.rows(slot, 1))
        for _, _, diagonal in block:
            mask = active.rows(slot, 1)
            cx.issue('mul', mask, mask, _positive(cx, diagonal))
        rows.append([(jac, response, emit_recip(cx, cx.select(mask, diagonal, 1.)))
                     for jac, response, diagonal in block])
        _release_scratch(cx, resident, *(tile for row in rows[-1] for tile in row))
    frame = _masked(cx, active, frame)
    friction = _masked(cx, active, friction)
    live, history_id = (cx.temp(count, 1, nl.int32) for _ in range(2))
    cx.issue('copy', live, active)
    cx.issue('fill', history_id, history_id, 0)
    cx.issue('copy_if', history_id, contact_id, active)
    resident = _resident(cx)
    source, seed = _seed(cx, contact_id, active, frame, friction, old_id, old_valid, old_frame, old_impulse)
    _release_scratch(cx, resident, source, seed)
    rotation = cx.temp(bodies, 1)
    cx.issue('sum_cols', rotation, cx.binary('abs', inv_inertia))
    fixed = _repeat(cx, cx.binary('le', cx.binary('add', rotation, inv_mass), 0.), 6)
    impulses, changes = (cx.temp((iterations + 1) * count, 3) for _ in range(2))
    velocities = cx.temp((iterations + 1) * bodies, 6)
    cx.issue('copy', impulses.rows(0, count), seed)
    cx.issue('copy', changes.rows(0, count), seed)
    velocity = velocities.rows(0, bodies)
    cx.issue('fill', velocity, velocity, 0.)
    resident = _resident(cx)
    for slot, block in enumerate(rows):
        for axis, (_, response, _) in enumerate(block):
            cx.issue('add', velocity, velocity, _change(cx, response, seed.rows(slot, 1).cols(axis)))
            _release_scratch(cx, resident)
    cx.issue('add', velocity, velocity, cvel)
    cx.issue('copy_if', velocity, cvel, fixed)
    for step in range(1, iterations + 1):
        previous = velocity
        velocity = velocities.rows(step * bodies, bodies)
        cx.issue('copy', velocity, previous)
        for slot, block in enumerate(rows):
            index = step * count + slot
            old = impulses.rows(index - count, 1)
            current, delta = impulses.rows(index, 1), changes.rows(index, 1)
            trial = _trial(cx, block[0], velocity, old.cols(0))
            positive = cx.binary('mul', active.rows(slot, 1), _positive(cx, trial))
            load = cx.select(positive, trial, 0.)
            cx.issue('copy', current.cols(0), load)
            cx.issue('sub', delta.cols(0), load, old.cols(0))
            cx.issue('add', velocity, velocity, _change(cx, block[0][1], delta.cols(0)))
            trials = _math._join(cx, *(_trial(cx, block[axis], velocity, old.cols(axis)) for axis in (1, 2)))
            pair = _ellipse(cx, trials, load, friction.rows(slot, 1))
            cx.issue('copy', current.cols(1, 2), pair)
            cx.issue('sub', delta.cols(1, 2), pair, old.cols(1, 2))
            first, second = (_change(cx, block[axis][1], delta.cols(axis)) for axis in (1, 2))
            cx.issue('add', velocity, velocity, cx.binary('add', first, second))
            _release_scratch(cx, resident)
        cx.issue('copy_if', velocity, cvel, fixed)
    outputs = source, history_id, live, frame, impulses, changes, velocities
    _release_scratch(cx, borrowed, *outputs)
    return outputs


def build(m=None, G=1, *, nbody, ncon, iterations, nhistory=None):
    """Specialize capacities and sweep count only. Cold starts use false old_valid."""
    if nhistory is None:
        nhistory = ncon
    if any(type(size) is not int or size < 1 for size in (nbody, ncon, nhistory)):
        raise ValueError('expected positive body, contact and history capacities')
    if type(iterations) is not int or iterations < 0:
        raise ValueError('iterations must be nonnegative')
    if m is not None:
        return m.cache((__name__, G, nbody, ncon, iterations, nhistory),
                       lambda: build(G=G, nbody=nbody, ncon=ncon, iterations=iterations, nhistory=nhistory))
    cx = _conv.Context(G)
    widths = (6, 1, 9, 2, 6, 3, 3, 1, 1, 2, 1, 1, 9, 3)
    sizes = (nbody,) * 3 + (ncon,) * 7 + (nhistory,) * 4
    integers = {'body_id', 'contact_id', 'valid', 'old_id', 'old_valid'}
    types = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    inputs = tuple(cx.temp(size, width, nl.int32 if dtype == np.int32 else nl.float32)
                   for size, width, dtype in zip(sizes, widths, types, strict=True))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(cvel, inv_mass, inv_inertia, body_id, arm, normal, material, contact_id, valid, friction,
               old_id, old_valid, old_frame, old_impulse):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, port in enumerate((cvel, inv_mass, inv_inertia, body_id, arm, normal, material, contact_id,
                                      valid, friction, old_id, old_valid, old_frame, old_impulse)):
            nisa.dma_copy(dst=slots[index], src=port)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)
