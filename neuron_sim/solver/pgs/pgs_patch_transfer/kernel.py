"""Transfer a runtime contact patch by fixed cyclic cone projections."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pgs_patch_transfer', (
    'pair', 'center', 'old_body_id', 'old_valid', 'old_pos', 'old_frame', 'old_impulse',
    'new_body_id', 'new_valid', 'new_pos', 'new_frame', 'friction', 'xipos', 'cvel', 'inv_mass', 'inv_inertia',
), ('impulse', 'achieved', 'residual', 'cvel'))


def _equal(cx, left, right):
    difference = cx.temp(*left.shape, nl.int32)
    cx.issue('sub', difference, left, right)
    zero = cx.binary('fill', left, 0.)
    result = cx.select(difference, zero, 1.)
    _math._release(cx, difference, zero)
    return result


def _masked(cx, mask, source):
    result = cx.binary('fill', source, 0.)
    for col in range(source.shape[1]):
        cx.issue('copy_if', result.cols(col), source.cols(col), mask)
    return result


def _blocks(cx, pair, center, ids, valid, pos, frame, values):
    count = ids.shape[0]
    owners = cx.temp(count, 2, nl.int32)
    origins = cx.temp(count, 3)
    for slot in range(count):
        cx.issue('copy', owners.rows(slot, 1), pair)
        cx.issue('copy', origins.rows(slot, 1), center)
    matches = []
    for side in range(2):
        first = _equal(cx, ids.cols(0), owners.cols(side))
        second = _equal(cx, ids.cols(1), owners.cols(1-side))
        cx.issue('mul', first, first, second)
        matches.append(first)
        cx.release(second)
    cx.release(owners)
    direction = cx.binary('sub', *matches)
    live = cx.binary('add', *matches)
    _math._release(cx, *matches)
    active = cx.select(valid, live, 0.)
    cx.release(live)
    clean = _masked(cx, active, values)
    arm = _masked(cx, active, pos)
    origin = _masked(cx, active, origins)
    cx.issue('sub', arm, arm, origin)
    _math._release(cx, origins, origin)
    rows = []
    for axis in range(3):
        basis = _masked(cx, active, frame.cols(3*axis, 3))
        signed = _math._scale(cx, direction, basis)
        moment = _math.emit_cross(cx, arm, signed)
        rows.append(_math._join(cx, signed, moment))
        _math._release(cx, basis, signed, moment)
    _math._release(cx, direction, active)
    return rows, arm, clean


def _wrench(cx, rows, impulse):
    total = cx.temp(1, 6)
    cx.issue('fill', total, total, 0.)
    for slot in range(impulse.shape[0]):
        for axis, row in enumerate(rows):
            term = _math._scale(cx, impulse.rows(slot, 1).cols(axis), row.rows(slot, 1))
            cx.issue('add', total, total, term)
            cx.release(term)
    return total


def _inverse_step(cx, vector):
    square = _math.emit_dot3(cx, vector, vector) if vector.shape[1] == 3 else cx.binary('mul', vector, vector)
    cx.issue('offset', square, square, 1.)
    inverse = emit_recip(cx, square, seed=_vector_recip, steps=0)
    cx.release(square)
    return inverse


def _project(cx, trial, mu, cone_step):
    normal, tangent = trial.cols(0), trial.cols(1, 2)
    squares = cx.binary('mul', tangent, tangent)
    norm2 = cx.binary('add', squares.cols(0), squares.cols(1))
    cx.release(squares)
    zero = cx.binary('le', norm2, 0.)
    safe = cx.binary('fill', zero, 1.)
    cx.issue('copy_if', norm2, safe, zero)
    inverse = emit_rsqrt(cx, norm2)
    length = cx.binary('mul', norm2, inverse)
    cx.issue('fill', safe, safe, 0.)
    cx.issue('copy_if', length, safe, zero)
    _math._release(cx, norm2, safe, zero)
    limit = cx.binary('mul', mu, normal)
    outside = cx.binary('greater', length, limit)
    negative = cx.binary('lt', normal, 0.)
    cx.issue('add', outside, outside, negative)
    _math._release(cx, limit, negative)
    boundary = cx.binary('mul', mu, length)
    cx.release(length)
    cx.issue('add', boundary, boundary, normal)
    positive = cx.binary('ge', boundary, 0.)
    projected = cx.select(positive, boundary, 0.)
    _math._release(cx, boundary, positive)
    cx.issue('mul', projected, projected, cone_step)
    cx.issue('copy_if', normal, projected, outside)
    cx.issue('mul', projected, projected, mu)
    cx.issue('mul', projected, projected, inverse)
    scaled = _math._scale(cx, projected, tangent)
    for col in range(2):
        cx.issue('copy_if', tangent.cols(col), scaled.cols(col), outside)
    _math._release(cx, outside, inverse, projected, scaled)


def _sweep(cx, rows, impulse, residual, step, mu, cone_step):
    for slot in range(impulse.shape[0]):
        block = [row.rows(slot, 1) for row in rows]
        previous = impulse.rows(slot, 1)
        trial = cx.temp(1, 3)
        for axis, row in enumerate(block):
            component = trial.cols(axis)
            _math._products(cx, component, ((row.cols(col), residual.cols(col)) for col in range(6)))
            cx.issue('mul', component, component, step.rows(slot, 1))
        cx.issue('add', trial, previous, trial)
        _project(cx, trial, mu.rows(slot, 1), cone_step.rows(slot, 1))
        change = cx.binary('sub', trial, previous)
        cx.issue('copy', previous, trial)
        cx.release(trial)
        update = _wrench(cx, block, change)
        cx.issue('sub', residual, residual, update)
        _math._release(cx, change, update)


def _commit(cx, pair, center, achieved, xipos, cvel, inv_mass, inv_inertia):
    count = cvel.shape[0]
    sign = cx.temp(count, 1)
    indices = cx.temp(1, 1, nl.int32)
    for body in range(count):
        cx.issue('fill', indices, indices, body)
        first, second = (_equal(cx, indices, pair.cols(side)) for side in range(2))
        cx.issue('sub', sign.rows(body, 1), second, first)
        _math._release(cx, first, second)
    cx.release(indices)
    forces = cx.temp(count, 3)
    arms = cx.temp(count, 3)
    moments = cx.temp(count, 3)
    for body in range(count):
        cx.issue('copy', arms.rows(body, 1), center)
        cx.issue('copy', forces.rows(body, 1), achieved.cols(0, 3))
        cx.issue('copy', moments.rows(body, 1), achieved.cols(3, 3))
    cx.issue('sub', arms, arms, xipos)
    torque = _math.emit_cross(cx, arms, forces)
    cx.issue('add', torque, torque, moments)
    _math._release(cx, arms, moments)
    angular = _math.emit_mat_vec(cx, inv_inertia, torque)
    linear = _math._scale(cx, inv_mass, forces)
    delta = _math._join(cx, angular, linear)
    _math._release(cx, torque, forces, angular, linear)
    owned = _masked(cx, sign, delta)
    signed = _math._scale(cx, sign, owned)
    _math._release(cx, sign, delta, owned)
    result = cx.binary('copy', cvel)
    candidate = cx.binary('add', cvel, signed)
    magnitude = cx.binary('abs', signed)
    cx.issue('copy_if', result, candidate, magnitude)
    _math._release(cx, candidate, signed, magnitude)
    return result


def emit(cx, pair, center, old_body_id, old_valid, old_pos, old_frame, old_impulse,
         new_body_id, new_valid, new_pos, new_frame, friction, xipos, cvel, inv_mass, inv_inertia, iterations):
    old, arm, history = _blocks(cx, pair, center, old_body_id, old_valid, old_pos, old_frame, old_impulse)
    target = _wrench(cx, old, history)
    _math._release(cx, *old, arm, history)
    rows, arm, mu = _blocks(cx, pair, center, new_body_id, new_valid, new_pos, new_frame, friction)
    step = _inverse_step(cx, arm)
    cone_step = _inverse_step(cx, mu)
    cx.release(arm)
    impulse = cx.temp(mu.shape[0], 3)
    cx.issue('fill', impulse, impulse, 0.)
    residual = cx.binary('copy', target)
    for _ in range(iterations):
        _sweep(cx, rows, impulse, residual, step, mu, cone_step)
    _math._release(cx, step, cone_step, mu)
    achieved = _wrench(cx, rows, impulse)
    cx.issue('sub', residual, target, achieved)
    _math._release(cx, target, *rows)
    velocity = _commit(cx, pair, center, achieved, xipos, cvel, inv_mass, inv_inertia)
    return impulse, achieved, residual, velocity


def build(m=None, G=1, *, old_slots, new_slots, nbody, iterations):
    """Specialize capacities and sweep count only; empty patches use clear valid bits."""
    sizes = (old_slots, new_slots, nbody, iterations)
    if any(type(size) is not int for size in sizes) or min(sizes[:2]) < 1 or nbody < 2 or iterations < 0:
        raise ValueError('expected positive capacities, at least two bodies and nonnegative iterations')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, old_slots=old_slots, new_slots=new_slots,
                                                           nbody=nbody, iterations=iterations))
    cx = _conv.Context(G)
    inputs = [cx.temp(1, 2, nl.int32), cx.temp(1, 3)]
    for count, width in ((old_slots, 3), (new_slots, 1)):
        inputs.extend((cx.temp(count, 2, nl.int32), cx.temp(count, 1, nl.int32),
                       cx.temp(count, 3), cx.temp(count, 9), cx.temp(count, width)))
    inputs.extend(cx.temp(nbody, width) for width in (3, 6, 1, 9))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(pair, center, old_body_id, old_valid, old_pos, old_frame, old_impulse,
               new_body_id, new_valid, new_pos, new_frame, friction, xipos, cvel, inv_mass, inv_inertia):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (pair, center, old_body_id, old_valid, old_pos, old_frame, old_impulse,
                   new_body_id, new_valid, new_pos, new_frame, friction, xipos, cvel, inv_mass, inv_inertia)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types)
