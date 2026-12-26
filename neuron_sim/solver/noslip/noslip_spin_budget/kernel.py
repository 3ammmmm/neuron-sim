"""Resident two-body tangent/spin correction with a shared impulse budget."""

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

BINDING = Binding('noslip_spin_budget', ('cvel', 'inv_mass', 'inv_inertia', 'body_id', 'frame', 'arm',
                                        'normal_impulse', 'friction', 'main_impulse', 'valid'),
                  ('impulse', 'cvel', 'slip'))


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'match':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'write_row':
            dst = _conv._view(slots, dest)
            mask = _conv._view(slots, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, left),
                                        predicate=mask.broadcast(3, dst.shape[3]))
        elif op == 'scale_rows':
            dst = _conv._view(slots, dest)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right).broadcast(3, dst.shape[3]),
                               op=nl.multiply, engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dest, left, right),))


def _row(tile, index):
    return tile.rows(index, 1)


def _write(cx, target, source, mask):
    if target.shape[1] == 1:
        cx.issue('copy_if', target, source, mask)
    else:
        cx.ops.append(('write_row', target.ref(), source.ref(), mask.ref()))
        cx.instructions['Vector'] += 1


def _gather(cx, field, masks):
    result = cx.temp(1, field.shape[1])
    cx.issue('fill', result, result, 0.)
    for body, mask in enumerate(masks):
        _write(cx, result, _row(field, body), mask)
    return result


def _endpoint(cx, index, mass, inertia, frame, arm):
    masks = []
    for body in range(mass.shape[0]):
        mask = cx.temp(1, 1, nl.uint32)
        cx.ops.append(('match', mask.ref(), index.ref(), body))
        cx.instructions['Vector'] += 1
        masks.append(mask)
    weight = _gather(cx, mass, masks)
    tensor = _gather(cx, inertia, masks)
    jac = cx.temp(3, 6)
    response = cx.temp(3, 6)
    for axis in range(3):
        direction = _row(jac, axis)
        linear = direction.cols(3, 3)
        if axis < 2:
            cx.issue('copy', linear, frame.cols(3 + 3 * axis, 3))
            torque = _math.emit_cross(cx, arm, linear)
            cx.issue('copy', direction.cols(0, 3), torque)
            cx.release(torque)
        else:
            cx.issue('fill', linear, linear, 0.)
            cx.issue('copy', direction.cols(0, 3), frame.cols(0, 3))
        angular = _math.emit_mat_t_vec(cx, tensor, direction.cols(0, 3))
        cx.issue('copy', _row(response, axis).cols(0, 3), angular)
        cx.release(angular)
    for col in range(3, 6):
        cx.issue('mul_rows', response.cols(col), jac.cols(col), weight)
    cx.release(weight)
    cx.release(tensor)
    return masks, jac, response


def _dot_rows(cx, matrix, vector):
    product = cx.binary('mul_rows', matrix, vector)
    result = cx.temp(matrix.shape[0], 1)
    cx.issue('sum_cols', result, product)
    cx.release(product)
    return result


def _slip(cx, ends, velocity):
    speeds = []
    for masks, jac, _ in ends:
        current = _gather(cx, velocity, masks)
        speeds.append(_dot_rows(cx, jac, current))
        cx.release(current)
    result = cx.binary('sub', speeds[1], speeds[0])
    for speed in speeds:
        cx.release(speed)
    return result


def _factor(cx, ends, coeff, radius):
    block = cx.temp(3, 3)
    for side, (_, jac, response) in enumerate(ends):
        for axis in range(3):
            column = _dot_rows(cx, jac, _row(response, axis))
            target = block.cols(axis)
            if side:
                cx.issue('add', target, target, column)
            else:
                cx.issue('copy', target, column)
            cx.release(column)
    active = cx.temp(3, 1)
    zero = cx.binary('fill', radius, 0.)
    funded = cx.binary('greater', radius, zero)
    for axis in range(3):
        mask = _row(active, axis)
        cx.issue('greater', mask, _row(block, axis).cols(axis), zero)
        cx.issue('mul', mask, mask, funded)
    cx.release(funded)
    cx.release(zero)
    cx.issue('mul', active, active, coeff)
    for axis in range(3):
        mask = cx.binary('mul_rows', active, _row(active, axis))
        column = block.cols(axis)
        reduced = cx.select(mask, column, 0.)
        disabled = cx.binary('le', _row(active, axis), 0.)
        cx.issue('copy_if', _row(reduced, axis), disabled, disabled)
        cx.issue('copy', column, reduced)
        for tile in (mask, reduced, disabled):
            cx.release(tile)
    inverse, failed = _chol.emit_factor(cx, block)
    ok = cx.binary('le', failed, 0.)
    cx.issue('mul_rows', active, active, ok)
    cx.release(ok)
    cx.release(failed)
    return block, inverse, active


def _square_norm(cx, value, reciprocal):
    scaled = cx.binary('mul', value, reciprocal)
    cx.issue('mul', scaled, scaled, scaled)
    total = cx.binary('add', _row(scaled, 0), _row(scaled, 1))
    cx.issue('add', total, total, _row(scaled, 2))
    cx.release(scaled)
    return total


def _budget(cx, normal, friction, main):
    zero = cx.binary('fill', friction, 0.)
    positive = cx.binary('greater', friction, zero)
    cx.release(zero)
    reciprocal = emit_recip_or(cx, friction, positive, 0., steps=0,
                               seed=lambda context, value: context.binary('recip_exact', value))
    masked = cx.select(positive, main, 0.)
    used = _square_norm(cx, masked, reciprocal)
    cx.release(masked)
    capacity = cx.binary('mul', normal, normal)
    unspent = cx.binary('greater', capacity, used)
    cx.release(capacity)
    zero = cx.binary('fill', used, 0.)
    nonzero = cx.binary('greater', used, zero)
    safe = cx.select(nonzero, used, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', used, used, inverse)
    balance = cx.binary('sub', normal, used)
    available = cx.binary('greater', balance, zero)
    cx.issue('mul', available, available, unspent)
    cx.release(unspent)
    radius = cx.select(available, balance, 0.)
    for tile in (used, nonzero, safe, inverse, zero, balance, available):
        cx.release(tile)
    return radius, reciprocal, positive


def _step(cx, ends, factor, radius, reciprocal, impulse, velocity):
    block, inverse, active = factor
    slip = _slip(cx, ends, velocity)
    rhs = cx.select(active, slip, 0.)
    cx.release(slip)
    _chol.emit_solve(cx, block, inverse, rhs)
    solved = cx.select(active, rhs, 0.)
    trial = cx.binary('sub', impulse, solved)
    cx.release(solved)
    cx.release(rhs)
    size = _square_norm(cx, trial, reciprocal)
    limit = cx.binary('mul', radius, radius)
    outside = cx.binary('greater', size, limit)
    safe = cx.select(outside, size, 1.)
    scale = emit_rsqrt(cx, safe)
    cx.issue('mul', scale, scale, radius)
    clamp = cx.select(outside, scale, 1.)
    cx.issue('mul_rows', trial, trial, clamp)
    change = cx.binary('sub', trial, impulse)
    cx.issue('copy', impulse, trial)
    for tile in (trial, size, limit, outside, safe, scale, clamp):
        cx.release(tile)
    for side, (masks, _, response) in enumerate(ends):
        terms = cx.temp(3, 6)
        cx.ops.append(('scale_rows', terms.ref(), response.ref(), change.ref()))
        cx.instructions['Vector'] += 1
        delta = cx.binary('add', _row(terms, 0), _row(terms, 1))
        cx.issue('add', delta, delta, _row(terms, 2))
        cx.release(terms)
        for body, mask in enumerate(masks):
            target = _row(velocity, body)
            updated = cx.binary('add' if side else 'sub', target, delta)
            _write(cx, target, updated, mask)
            cx.release(updated)
        cx.release(delta)
    cx.release(change)


def emit(cx, cvel, inv_mass, inv_inertia, body_id, frame, arm, normal_impulse, friction, main_impulse, valid,
         iterations):
    """Borrow resident inputs, unroll whole sweeps, then measure all final slips."""
    count = valid.shape[0]
    velocity = cx.binary('copy', cvel)
    impulse = cx.binary('fill', friction, 0.)
    slip = cx.temp(3 * count, 1)
    contacts = []
    for slot in range(count):
        axes = cx.temp(1, 9)
        arms = cx.temp(1, 6)
        for target, field in ((axes, frame), (arms, arm)):
            cx.issue('fill', target, target, 0.)
            _write(cx, target, _row(field, slot), _row(valid, slot))
        ends = [_endpoint(cx, _row(body_id, slot).cols(side), inv_mass, inv_inertia, axes, arms.cols(side * 3, 3))
                for side in range(2)]
        cx.release(axes)
        cx.release(arms)
        normal = cx.select(_row(valid, slot), _row(normal_impulse, slot), 0.)
        radius, reciprocal, positive = _budget(cx, normal, friction.rows(slot * 3, 3), main_impulse.rows(slot * 3, 3))
        factor = _factor(cx, ends, positive, radius)
        cx.release(normal)
        cx.release(positive)
        contacts.append((ends, factor, radius, reciprocal, impulse.rows(slot * 3, 3)))
    for _ in range(iterations):
        for contact in contacts:
            _step(cx, *contact, velocity)
    for slot, (ends, factor, radius, reciprocal, _) in enumerate(contacts):
        final = _slip(cx, ends, velocity)
        cx.issue('copy', slip.rows(slot * 3, 3), final)
        for masks, jac, response in ends:
            for tile in (*masks, jac, response):
                cx.release(tile)
        for tile in (*factor, radius, reciprocal, final):
            cx.release(tile)
    return impulse, velocity, slip


def build(m=None, G=1, *, nbody=None, nslot=1, iterations=1):
    if nbody is None:
        nbody = m.nbody if m is not None else 2
    if min(nbody, nslot) < 1 or iterations < 0:
        raise ValueError('positive nbody and nslot and nonnegative iterations required')
    if m is not None:
        return m.cache((__name__, G, nbody, nslot, iterations),
                       lambda: build(G=G, nbody=nbody, nslot=nslot, iterations=iterations))
    cx = _conv.Context(G)
    sizes = ((nbody, 6), (nbody, 1), (nbody, 9), (nslot, 2), (nslot, 9), (nslot, 6), (nslot, 1),
             (3 * nslot, 1), (3 * nslot, 1), (nslot, 1))
    inputs = [cx.temp(*size, nl.int32 if index in (3, 9) else nl.float32) for index, size in enumerate(sizes)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(cvel, inv_mass, inv_inertia, body_id, frame, arm, normal_impulse, friction, main_impulse, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((cvel, inv_mass, inv_inertia, body_id, frame, arm, normal_impulse,
                                        friction, main_impulse, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    types = tuple(np.int32 if index in (3, 9) else np.float32 for index in range(len(inputs)))
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def noslip_spin_budget(cvel, inv_mass, inv_inertia, body_id, frame, arm, normal_impulse, friction, main_impulse,
                       valid, iterations, *, G=1):
    """Run physical NKI batches and restore the logical contact and body axes."""
    nenv, nslot = valid.shape
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    if not nenv or not nslot:
        return np.empty_like(friction), cvel.copy(), np.empty_like(friction)
    kernel = build(G=G, nbody=cvel.shape[1], nslot=nslot, iterations=iterations)
    data = SimpleNamespace(**locals())
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return tuple(np.concatenate(parts).reshape(-1, *field.shape[1:])[:nenv]
                 for parts, field in zip(zip(*batches, strict=True), (friction, cvel, friction), strict=True))
