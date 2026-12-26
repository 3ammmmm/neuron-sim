"""Physical batch kernel for sleep reset and history invalidation."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('sleep_reset_history',
                  ('state', 'target', 'body_island', 'sleeping', 'wake', 'edges', 'env_reset', 'body_reset', 'frozen'),
                  ('body_island', 'affected', 'wake', 'state', 'sleeping'))


def _issue(cx, op, dest, left, right=None):
    cx.ops.append((op, dest.ref(), left.ref(), right.ref() if right is not None else None))
    cx.instructions['Vector'] += 1


def _closure(cx, graph, scratch):
    for pivot in range(graph.shape[0]):
        _issue(cx, 'product', scratch, graph.cols(pivot), graph.rows(pivot, 1))
        _issue(cx, 'union', graph, graph, scratch)


def emit(cx, state, target, old, sleeping, wake, edges, env_reset, body_reset, frozen):
    """Compute both reachability relations, then commit without advancing time."""
    count = old.shape[0]

    def bits(width=1):
        return cx.temp(count, width, nl.int32)

    def project(graph, values):
        result = bits()
        _issue(cx, 'outer_mul', scratch, graph, values)
        cx.issue('sum_cols', result, scratch)
        return result

    ids = bits()
    for index in range(count):
        row = ids.rows(index, 1)
        cx.issue('fill', row, row, index)
    live = cx.temp(1, 1, nl.int32)
    cx.issue('le', live, frozen, 0)
    selected = bits()
    _issue(cx, 'union', selected, body_reset, env_reset)
    _issue(cx, 'product', selected, selected, live)
    current, scratch = bits(count), bits(count)
    _issue(cx, 'outer_eq', current, ids, ids)
    left, right = bits(), bits()
    for slot in range(edges.shape[0]):
        edge = edges.rows(slot, 1)
        _issue(cx, 'endpoint', left, ids, edge.cols(0))
        _issue(cx, 'endpoint', right, ids, edge.cols(1))
        _issue(cx, 'product', left, left, edge.cols(2))
        _issue(cx, 'product', left, left, live)
        for start, end in ((left, right), (right, left)):
            _issue(cx, 'outer_mul', scratch, start, end)
            _issue(cx, 'union', current, current, scratch)
    cx.release(left)
    cx.release(right)
    _closure(cx, current, scratch)

    lower = bits(count)
    _issue(cx, 'outer_gt', lower, ids, ids)
    cx.issue('mul', scratch, lower, current)
    first = bits()
    cx.issue('sum_cols', first, scratch)
    cx.issue('le', first, first, 0)
    rank = project(lower, first)
    cx.release(lower)
    cx.issue('mul', rank, rank, first)
    labels = project(current, rank)
    _issue(cx, 'commit', labels, old, frozen)
    for tile in (ids, first, rank):
        cx.release(tile)

    _issue(cx, 'outer_xor', scratch, sleeping, sleeping)
    cx.issue('mul', scratch, scratch, current)
    clear = bits()
    cx.issue('sum_cols', clear, scratch)
    cx.issue('ge', clear, clear, 1)
    nonnegative = bits()
    cx.issue('ge', nonnegative, old, 0)
    _issue(cx, 'outer_xor', scratch, old, old)
    _issue(cx, 'is_zero', scratch, scratch)
    _issue(cx, 'product', scratch, scratch, nonnegative)
    _issue(cx, 'union', current, current, scratch)
    _closure(cx, current, scratch)
    affected = project(current, selected)
    cx.issue('ge', affected, affected, 1)
    _issue(cx, 'union', clear, clear, affected)
    for tile in (current, scratch, nonnegative, live):
        cx.release(tile)

    result = cx.temp(*state.shape)
    zeros = cx.temp(count, 7)
    cx.issue('fill', zeros, zeros, 0)
    cx.issue('copy', result, state)
    stop = bits()
    cx.issue('mul', stop, sleeping, clear)
    _issue(cx, 'commit', result.cols(7, 6), zeros.cols(0, 6), stop)
    _issue(cx, 'commit', result.cols(13, 7), zeros, clear)
    _issue(cx, 'commit', result.cols(0, 13), target, selected)
    keep, asleep, history = bits(), bits(), bits()
    cx.issue('le', keep, clear, 0)
    cx.issue('mul', asleep, sleeping, keep)
    cx.issue('mul', history, wake, keep)
    for tile in (stop, zeros, keep, clear, selected):
        cx.release(tile)
    return labels, affected, history, result, asleep


def execute_ops(tiles, ops):
    for op, dest, left, right in ops:
        dst = _conv._view(tiles, dest)
        src = _conv._view(tiles, left)
        if op in ('outer_mul', 'outer_eq', 'outer_gt', 'outer_xor'):
            rhs = tiles[right[0]].reshape((128, dst.shape[1], 1, dst.shape[3])).broadcast(2, dst.shape[2])
            lhs = src.broadcast(3, dst.shape[3]) if src.shape[3] == 1 else src
            func = {'outer_mul': nl.multiply, 'outer_eq': nl.equal, 'outer_gt': nl.greater,
                    'outer_xor': nl.bitwise_xor}[op]
            nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs, op=func, engine=nisa.vector_engine)
        elif op in ('product', 'union', 'endpoint'):
            rhs = _conv._view(tiles, right)
            if rhs.shape[2] != dst.shape[2]:
                rhs = rhs.broadcast(2, dst.shape[2])
            if rhs.shape[3] != dst.shape[3]:
                rhs = rhs.broadcast(3, dst.shape[3])
            lhs = src.broadcast(3, dst.shape[3]) if src.shape[3] != dst.shape[3] else src
            func = {'product': nl.multiply, 'union': nl.maximum, 'endpoint': nl.equal}[op]
            nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs, op=func, engine=nisa.vector_engine)
        elif op == 'is_zero':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        elif op == 'commit':
            mask = _conv._view(tiles, right).view(nl.uint32)
            if mask.shape[2] != dst.shape[2]:
                mask = mask.broadcast(2, dst.shape[2])
            if mask.shape[3] != dst.shape[3]:
                mask = mask.broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        else:
            _conv.execute_ops(tiles, ((op, dest, left, right),))


def build(nbody, nedge, G=1):
    """Pack state as xpos/xquat/qvel/warmstart/quiet_time, target as its first 13 columns.

    Edge rows are (left, right, valid); use one invalid row for zero capacity.
    Body flags and signed labels are single columns; environment flags are scalars.
    """
    if nbody < 1 or nedge < 0:
        raise ValueError('expected positive body count and nonnegative edge capacity')
    cx = _conv.Context(G)
    body = (nbody, 1, nl.int32)
    env = (1, 1, nl.int32)
    sizes = ((nbody, 20), (nbody, 13), body, body, body, (max(1, nedge), 3, nl.int32), env, body, env)
    inputs = tuple(cx.temp(*size) for size in sizes)
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(state, target, old, sleeping, wake, edges, env_reset, body_reset, frozen):
        tiles = [nl.ndarray(shape, dtypes[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, data in enumerate((state, target, old, sleeping, wake, edges, env_reset, body_reset, frozen)):
            nisa.dma_copy(dst=tiles[idx], src=data)
        execute_ops(tiles, ops)
        results = []
        for idx in outputs:
            output = nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[idx])
            results.append(output)
        return tuple(results)

    cx.instructions['DMA'] = len(inputs) + len(outputs)
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)
