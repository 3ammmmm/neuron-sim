"""External excitation on standalone sleep-island ports, with runtime history."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sleep_excitation',
                  ('members', 'asleep', 'fixed', 'xpos', 'point', 'xfrc_applied', 'inv_mass', 'inv_inertia',
                   'old_members', 'old_activity', 'dt', 'decay', 'single_limit', 'accumulated_limit'),
                  ('delta_qvel', 'island_load', 'reason', 'wake', 'history_members', 'activity'))


def _vector(cx, op, dst, left, right=None):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref() if right is not None else None))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'sum_rows':
            src = _conv._view(slots, left).permute((0, 1, 3, 2))
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=src, axis=(3,), op=nl.add, engine=nisa.vector_engine)
        elif op == 'member_load':
            dst = _conv._view(slots, dest)
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, left).broadcast(2, dst.shape[2]),
                                        predicate=_conv._view(slots, right).view(nl.uint32))
        elif op in ('sub_row', 'at_limit'):
            dst = _conv._view(slots, dest)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right).broadcast(2, dst.shape[2]),
                               op=nl.subtract if op == 'sub_row' else nl.greater_equal, engine=nisa.vector_engine)
        elif op == 'mul_column':
            dst = _conv._view(slots, dest)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right).broadcast(3, dst.shape[3]),
                               op=nl.multiply, engine=nisa.vector_engine)
        elif op == 'row':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, left).permute((0, 1, 3, 2)),
                             engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _row(cx, column):
    row = cx.temp(1, column.shape[0])
    _vector(cx, 'row', row, column)
    return row


def _sum(cx, values):
    total = cx.temp(values.shape[0], 1)
    cx.issue('sum_cols', total, values)
    return total


def _motion(cx, fixed, xpos, point, wrench, mass, inertia, dt):
    arm = cx.binary('sub', point, xpos)
    force = wrench.cols(0, 3)
    torque = _math.emit_cross(cx, arm, force)
    cx.release(arm)
    cx.issue('add', torque, torque, wrench.cols(3, 3))
    angular = _math.emit_mat_vec(cx, inertia, torque)
    cx.release(torque)
    delta = cx.temp(fixed.shape[0], 6)
    _vector(cx, 'mul_column', delta.cols(0, 3), force, mass)
    cx.issue('copy', delta.cols(3, 3), angular)
    cx.release(angular)
    zero = cx.binary('fill', mass, 0.)
    for col in range(6):
        cx.issue('mul_rows', delta.cols(col), delta.cols(col), dt)
        cx.issue('copy_if', delta.cols(col), zero, fixed)
    cx.release(zero)
    squares = cx.binary('mul', delta, delta)
    norm2 = _sum(cx, squares)
    cx.release(squares)
    positive = cx.binary('ge', norm2, 2.**-149)
    safe = cx.select(positive, norm2, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.release(positive)
    finite = cx.binary('lt', norm2, float('inf'))
    factor = cx.select(finite, inverse, 1.)
    cx.release(finite)
    cx.release(inverse)
    cx.issue('mul', norm2, norm2, factor)
    length = _row(cx, norm2)
    cx.release(norm2)
    return delta, length


def _inherit(cx, current, old, activity):
    count = current.shape[0]
    inherited = cx.temp(count, 1)
    difference = cx.temp(*old.shape)
    for index in range(count):
        _vector(cx, 'sub_row', difference, old, current.rows(index, 1))
        cx.issue('mul', difference, difference)
        mismatch = _sum(cx, difference)
        same = cx.binary('lt', mismatch, 0.5)
        cx.release(mismatch)
        cx.issue('mul', same, same, activity)
        _vector(cx, 'sum_rows', inherited.rows(index, 1), same)
        cx.release(same)
    cx.release(difference)
    return inherited


def emit(cx, members, asleep, fixed, xpos, point, wrench, mass, inertia, old, activity, dt, decay, single, accumulated):
    """Borrow inputs; return six owned tiles. Use execute_ops for lowering."""
    delta, length = _motion(cx, fixed, xpos, point, wrench, mass, inertia, dt)
    dynamic = _row(cx, fixed)
    cx.issue('lt', dynamic, dynamic, 0.5)
    current = cx.binary('mul_rows', members, dynamic)
    cx.release(dynamic)
    loads = cx.binary('fill', current, 0.)
    _vector(cx, 'member_load', loads, length, current)
    cx.release(length)
    load = _sum(cx, loads)
    cx.release(loads)
    awake = _row(cx, asleep)
    cx.issue('lt', awake, awake, 0.5)
    active = cx.binary('mul_rows', current, awake)
    cx.release(awake)
    eligible = _sum(cx, active)
    cx.release(active)
    cx.issue('lt', eligible, eligible, 0.5)
    occupied = _sum(cx, current)
    cx.issue('ge', occupied, occupied, 1.)
    cx.issue('mul', eligible, eligible, occupied)
    cx.release(occupied)

    total = _inherit(cx, current, old, activity)
    cx.issue('mul_rows', total, total, decay)
    cx.issue('add', total, total, load)
    reason = cx.temp(*load.shape)
    hit = cx.temp(*load.shape)
    _vector(cx, 'at_limit', reason, load, single)
    _vector(cx, 'at_limit', hit, total, accumulated)
    cx.issue('scale', hit, hit, 2.)
    cx.issue('add', reason, reason, hit)
    cx.issue('mul', reason, reason, eligible)
    cx.issue('lt', hit, reason, 0.5)
    cx.issue('mul', eligible, eligible, hit)
    pending = cx.select(eligible, total, 0.)
    cx.release(total)
    cx.release(eligible)
    cx.issue('ge', hit, reason, 1.)
    requests = cx.temp(*current.shape)
    _vector(cx, 'mul_column', requests, current, hit)
    cx.release(hit)
    wake = cx.temp(current.shape[1], 1, nl.int32)
    _vector(cx, 'sum_rows', wake, requests)
    cx.release(requests)
    return delta, load, reason, wake, current, pending


def build(m=None, G=1, *, nbody=None, nisland=None):
    """Specialize only the capacities. Pass zeroed old ports on reset."""
    if nbody is None:
        nbody = m.nbody if m is not None else 1
    if nisland is None:
        nisland = nbody
    if m is not None:
        return m.cache((__name__, G, nbody, nisland), lambda: build(G=G, nbody=nbody, nisland=nisland))
    if any(type(size) is not int or size < 1 for size in (nbody, nisland)):
        raise ValueError('positive body and island capacities required')
    cx = _conv.Context(G)
    inputs = [cx.temp(nisland, nbody, nl.int32), cx.temp(nbody, 1, nl.int32), cx.temp(nbody, 1, nl.int32)]
    inputs.extend(cx.temp(nbody, width) for width in (3, 3, 6, 1, 9))
    inputs.extend((cx.temp(nisland, nbody, nl.int32), cx.temp(nisland, 1)))
    inputs.extend(cx.temp(1, 1) for _ in range(4))
    outputs = list(emit(cx, *inputs))
    for index in (2, 4):
        source = outputs[index]
        outputs[index] = cx.temp(*source.shape, nl.int32)
        cx.issue('copy', outputs[index], source)
        cx.release(source)
    indices = tuple(tile.slot for tile in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(members, asleep, fixed, xpos, point, wrench, mass, inertia, old, activity,
               dt, decay, single, accumulated):
        args = (members, asleep, fixed, xpos, point, wrench, mass, inertia, old, activity,
                dt, decay, single, accumulated)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        execute_ops(slots, ops)
        result = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types)
