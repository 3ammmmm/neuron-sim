"""Frame-local sleep bridges on resident per-environment connectivity matrices."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('sleep_bridge',
                  ('base', 'dynamic', 'old_time', 'old_asleep', 'edges', 'valid', 'excitation', 'reset'),
                  ('nisland', 'body_island', 'members', 'island_time', 'quiet_time', 'asleep', 'active',
                   'wake', 'first_awake'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
SleepBridge = NamedTuple('SleepBridge', [(name, np.ndarray) for name in BINDING.writes])


class Spec(NamedTuple):
    nbody: int
    nedge: int


def bind(body_island, dynamic, quiet_time, asleep, edges, valid, wake, *, reset=None):
    """Pack signed labels losslessly; reserve one disabled slot for an empty edge list."""
    nenv, nbody = body_island.shape
    if reset is None:
        reset = np.zeros(nenv, bool)
    if body_island.dtype.kind != 'i' or quiet_time.dtype != np.float32:
        raise TypeError('expected signed labels and float32 timers')
    if any(field.shape != body_island.shape for field in (dynamic, quiet_time, asleep, wake)):
        raise ValueError('inconsistent body shapes')
    if reset.shape != (nenv,) or any(mask.dtype != np.bool_ for mask in (dynamic, asleep, valid, wake, reset)):
        raise ValueError('expected boolean masks with one reset bit per environment')
    if valid.ndim != 2 or valid.shape[0] != nenv or edges.shape != (*valid.shape, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edge pairs and matching validity mask')
    endpoints = edges[valid]
    if (endpoints < 0).any() or (endpoints >= nbody).any():
        raise ValueError('enabled endpoint out of range')
    if not valid.shape[1]:
        edges = np.zeros((nenv, 1, 2), np.int32)
        valid = np.zeros((nenv, 1), bool)
    if not nbody:
        nbody = 1
        body_island = np.zeros((nenv, 1), np.int32)
        dynamic = asleep = wake = np.zeros((nenv, 1), bool)
        quiet_time = np.zeros((nenv, 1), np.float32)
    labels = body_island.astype(np.int64)
    base = np.stack([(labels >> shift) & 65535 for shift in range(0, 64, 16)], axis=1).astype(np.int32)
    data = _Data(nenv, np.float32, base, dynamic, quiet_time, asleep, edges, valid, wake, reset,
                 np.empty(nenv, np.int32), np.empty_like(labels, np.int32), np.empty((nenv, nbody, nbody), bool),
                 np.empty_like(quiet_time), np.empty_like(quiet_time), *(np.empty_like(dynamic) for _ in range(4)))
    return Spec(nbody, valid.shape[1]), data


def run(body_island, dynamic, quiet_time, asleep, edges, valid, wake, *, reset=None, G=1):
    """Run the independent binding on NKI, returning the nine output fields."""
    spec, data = bind(body_island, dynamic, quiet_time, asleep, edges, valid, wake, reset=reset)
    result = build(spec, G).simulate(data)
    count = body_island.shape[1]
    return SleepBridge(result.nisland, result.body_island[:, :count], result.members[:, :count, :count],
                       *(getattr(result, name)[:, :count] for name in BINDING.writes[3:]))


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind in ('equal', 'union', 'product', 'lower'):
            dst = _conv._view(slots, dest)
            lhs = _conv._view(slots, left)
            rhs = _conv._view(slots, right)
            if lhs.shape[2] == 1 and dst.shape[2] != 1:
                lhs = lhs.broadcast(2, dst.shape[2])
            if lhs.shape[3] != dst.shape[3]:
                lhs = lhs.broadcast(3, dst.shape[3])
            if rhs.shape[3] != dst.shape[3]:
                rhs = rhs.reshape((128, dst.shape[1], 1, dst.shape[3]))
            if rhs.shape[2] != dst.shape[2]:
                rhs = rhs.broadcast(2, dst.shape[2])
            if kind == 'equal':
                func = nl.equal
            elif kind == 'union':
                func = nl.maximum
            elif kind == 'lower':
                func = nl.greater
            else:
                func = nl.multiply
            nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs, op=func, engine=nisa.vector_engine)
        elif kind == 'row_copy':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left).reshape((128, dst.shape[1], 1, dst.shape[3]))
            nisa.tensor_copy(dst=dst, src=src.broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif kind == 'total':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op=nl.add,
                               axis=(2, 3), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx, spec):
    """Emit masked adjacency, Warshall closure, dense root ranks and sleep commit."""
    fields = cx.fields
    count = spec.nbody
    square = count, count

    def op(kind, left, right=None, shape=square, dst=None):
        if dst is None:
            dst = cx.temp(*shape)
        cx.ops.append((kind, dst.ref(), left.ref(), None if right is None else right.ref()))
        cx.instructions['Vector'] += 1
        return dst

    def reduce(kind, matrix):
        result = cx.temp(count, 1)
        cx.issue(kind, result, matrix)
        cx.release(matrix)
        return result

    def invert(mask):
        return cx.binary('lt', mask, .5)

    ids = cx.temp(count, 1)
    for body in range(count):
        item = ids.rows(body, 1)
        cx.issue('fill', item, item, float(body))
    graph = op('equal', ids, ids)
    for part in range(4):
        word = cx.binary('copy', fields['base'].rows(part * count, count))
        same = op('equal', word, word)
        if part == 0:
            match = same
        else:
            cx.issue('mul', match, match, same)
            cx.release(same)
        if part == 3:
            assigned = cx.binary('lt', word, 32768.)
            op('product', assigned, match, dst=match)
            cx.release(assigned)
        cx.release(word)
    op('union', graph, match, dst=graph)
    cx.release(match)
    for slot in range(spec.nedge):
        pair = fields['edges'].rows(slot, 1)
        left, right = (op('equal', pair.cols(side), ids, ids.shape) for side in range(2))
        op('product', fields['valid'].rows(slot, 1), left, dst=left)
        for source, target in ((left, right), (right, left)):
            link = op('product', source, target)
            op('union', graph, link, dst=graph)
            cx.release(link)
        cx.release(left)
        cx.release(right)
    dynamic = cx.binary('copy', fields['dynamic'])
    enabled = op('product', dynamic, dynamic)
    cx.issue('mul', graph, graph, enabled)
    cx.release(enabled)
    for pivot in range(count):
        path = op('product', graph.cols(pivot), graph.rows(pivot, 1))
        op('union', graph, path, dst=graph)
        cx.release(path)

    lower = op('lower', ids, ids)
    earlier = reduce('sum_cols', cx.binary('mul', lower, graph))
    roots = cx.binary('mul', dynamic, invert(earlier))
    op('total', roots, dst=fields['nisland'])
    ranks = reduce('sum_cols', op('product', lower, roots))
    cx.release(lower)
    leader = cx.binary('mul', roots, cx.binary('offset', ranks, 1.))
    numbers = reduce('sum_cols', op('product', graph, leader))
    labels = cx.binary('offset', numbers, -1.)
    cx.issue('copy', fields['body_island'], labels)
    members = op('equal', ids, labels)
    cx.issue('copy', fields['members'], members)

    def any_member(mask):
        return cx.binary('ge', reduce('sum_cols', op('product', graph, mask)), 1.)

    old = cx.binary('copy', fields['old_asleep'])
    mixed = cx.binary('mul', any_member(old), any_member(invert(old)))
    excited = any_member(cx.binary('copy', fields['excitation']))
    event = op('union', mixed, excited, ids.shape)
    keep = invert(fields['reset'])
    propagated = op('product', keep, event, ids.shape)
    retained = op('product', keep, cx.binary('mul', dynamic, invert(event)), ids.shape)
    sleeping = cx.binary('mul', retained, old)
    cx.issue('copy', fields['wake'], propagated)
    cx.issue('mul', fields['first_awake'], old, propagated)
    cx.issue('copy', fields['asleep'], sleeping)
    cx.issue('sub', fields['active'], dynamic, sleeping)

    timers = cx.select(retained, fields['old_time'], 0.)
    ordered = op('equal', timers, timers, ids.shape)
    missing = invert(ordered)
    clocks = op('row_copy', cx.select(ordered, timers, float('inf')))
    nan = cx.temp(count, 1)
    cx.issue('fill', nan, nan, float('nan'))
    for mask, name in ((graph, 'quiet_time'), (members, 'island_time')):
        minimum = reduce('min_cols', cx.select(mask, clocks, float('inf')))
        has_nan = reduce('sum_cols', op('product', mask, missing))
        cx.issue('copy_if', minimum, nan, has_nan)
        cx.release(has_nan)
        occupied = cx.temp(count, 1)
        cx.issue('sum_cols', occupied, mask)
        cx.issue('fill', fields[name], fields[name], 0.)
        cx.issue('copy_if', fields[name], minimum, occupied)
        cx.release(minimum)
        cx.release(occupied)


def build(m: Spec, G=1) -> _conv.Kernel:
    if min(m) < 1:
        raise ValueError('expected positive physical body and edge capacities')
    cx = _conv.Context(G)
    body = m.nbody, 1
    inputs = ((4 * m.nbody, 1), body, body, body, (m.nedge, 2), (m.nedge, 1), body, (1, 1))
    outputs = ((1, 1), body, (m.nbody, m.nbody), *(body,) * 6)
    names = BINDING.reads + BINDING.writes
    for name, shape in zip(names, inputs + outputs, strict=True):
        dtype = nl.float32 if name in ('old_time', 'island_time', 'quiet_time') else nl.int32
        cx.fields[name] = cx.temp(*shape, dtype)
    cx.instructions['DMA'] = len(names)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(base, dynamic, old_time, old_asleep, edges, valid, excitation, reset):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (base, dynamic, old_time, old_asleep, edges, valid, excitation, reset)
        for index in range(8):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, ops)
        result = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(8, 17)]
        for index in range(9):
            nisa.dma_copy(dst=result[index], src=slots[index + 8])
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7], result[8]

    types = tuple(np.float32 if dtype == nl.float32 else np.int32 for dtype in dtypes[:8])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:8], types)
