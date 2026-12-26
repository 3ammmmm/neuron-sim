"""Reverse lookup for resident, already-selected contact records."""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv

OPERATOR = Operator(
    name="capped_contact_reverse_map",
    summary="Find the original packed contact row of each kept slot record inside the caller's kernel context.",
    reference=(),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)


def _op(cx, name, dst, left, right=None):
    cx.ops.append((name, dst.ref(), left.ref(), None if right is None else right.ref()))
    cx.instructions['Vector'] += 1


def execute_ops(tiles, ops, lower=_conv.execute_ops):
    for instruction in ops:
        name, dest, left, right = instruction
        if not name.startswith('reverse_'):
            lower(tiles, (instruction,))
            continue
        dst, data = (_conv._view(tiles, ref) for ref in (dest, left))
        if name == 'reverse_max':
            nisa.tensor_reduce(dst=dst, data=data, axis=(3,), op=nl.max)
        elif name == 'reverse_min':
            nisa.tensor_reduce(dst=dst, data=data.permute((0, 1, 3, 2)), axis=(3,), op=nl.min)
        else:
            rhs = _conv._view(tiles, right).broadcast(2, data.shape[2])
            func = {'reverse_sub': nl.subtract, 'reverse_xor': nl.bitwise_xor,
                    'reverse_equal': nl.equal, 'reverse_less': nl.less}[name]
            nisa.tensor_tensor(dst=dst, data1=data, data2=rhs, op=func, engine=nisa.vector_engine)


def _narrow(cx, eligible, score, masked, minimum, same):
    cx.issue('fill', masked, masked, float('inf'))
    cx.issue('copy_if', masked, score, eligible)
    _op(cx, 'reverse_min', minimum, masked)
    _op(cx, 'reverse_equal', same, score, minimum)
    cx.issue('mul', eligible, eligible, same)


def emit(cx, slots, kept, dense, nrow, source, valid):
    """Write (original row, validity) in requested slot order; holes are (-1, 0).

    Field dictionaries have geom/dim/pos/dist/frame, plus cand on the kept side.
    All tiles are [128,G,records,components]; dense[:nrow] is the unfiltered
    table of *this* lane. Only the sign of cand matters, not its numbering.
    """
    rows = dense['dim'].shape[0]
    cx.issue('fill', source, source, -1)
    cx.issue('fill', valid, valid, 0)
    if not rows or not len(slots):
        return
    ordinal, available, eligible, score, masked, same = (cx.temp(rows, 1) for _ in range(6))
    minimum = cx.temp(1, 1)
    for index in range(rows):
        cx.issue('fill', ordinal.rows(index, 1), ordinal.rows(index, 1), index)
    _op(cx, 'reverse_less', available, ordinal, nrow)
    for offset, slot in enumerate(slots):
        cx.issue('ge', minimum, kept['cand'].rows(slot, 1), 0)
        cx.issue('mul_rows', eligible, available, minimum)
        for name in ('geom', 'dim'):
            for component in range(dense[name].shape[1]):
                diff = cx.temp(rows, 1, nl.int32)
                _op(cx, 'reverse_xor', diff, dense[name].cols(component), kept[name].rows(slot, 1).cols(component))
                cx.issue('fill', minimum, minimum, 0)
                _op(cx, 'reverse_equal', same, diff, minimum)
                cx.issue('mul', eligible, eligible, same)
                cx.release(diff)
        for name in ('pos', 'dist', 'frame'):
            delta = cx.temp(*dense[name].shape)
            _op(cx, 'reverse_sub', delta, dense[name], kept[name].rows(slot, 1))
            cx.issue('mask_bits', delta, delta, 0x7fffffff)
            if delta.shape[1] > 1:
                _op(cx, 'reverse_max', score, delta)
            else:
                cx.issue('copy', score, delta)
            cx.release(delta)
            _narrow(cx, eligible, score, masked, minimum, same)
        _narrow(cx, eligible, ordinal, masked, minimum, same)
        bit = valid.rows(offset, 1)
        cx.issue('lt', bit, minimum, rows)
        winner = cx.temp(1, 1, nl.int32)
        cx.issue('copy', winner, minimum)
        cx.issue('copy_if', source.rows(offset, 1), winner, bit)
        cx.release(winner)
        cx.issue('sub', available, available, eligible)
    for tile in (minimum, ordinal, available, eligible, score, masked, same):
        cx.release(tile)
