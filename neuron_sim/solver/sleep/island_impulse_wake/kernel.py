"""Frame-local contact response and wake propagation on resident NKI tiles."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding


class WakeResult(NamedTuple):
    delta_cvel: np.ndarray
    excited: np.ndarray
    wake: np.ndarray
    first: np.ndarray
    first_cvel: np.ndarray
    quiet_time: np.ndarray
    asleep: np.ndarray


BINDING = Binding('island_impulse_wake',
                  ('body_island', 'dynamic', 'quiet_time', 'asleep', 'inv_mass', 'inv_inertia', 'body_id',
                   'arm', 'frame', 'contact_id', 'valid', 'impulse', 'linear_threshold', 'angular_threshold',
                   'edges', 'edge_valid'), WakeResult._fields)
_INT = {'body_island', 'dynamic', 'asleep', 'body_id', 'contact_id', 'valid', 'edges', 'edge_valid'}


def _issue(cx, op, dst, left, right):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref()))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op not in ('xor_rows', 'outer', 'expand_if', 'scale_cols'):
            _conv.execute_ops(slots, (instruction,))
            continue
        dst, lhs, rhs = (_conv._view(slots, ref) for ref in (dest, left, right))
        if op == 'xor_rows':
            nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs.broadcast(2, dst.shape[2]),
                               op=nl.bitwise_xor, engine=nisa.vector_engine)
        elif op in ('outer', 'scale_cols'):
            nisa.tensor_tensor(dst=dst, data1=lhs.broadcast(3, dst.shape[3]) if op == 'outer' else lhs,
                               data2=rhs.permute((0, 1, 3, 2)).broadcast(2, dst.shape[2]),
                               op=nl.multiply, engine=nisa.vector_engine)
        else:
            nisa.tensor_copy_predicated(dst=dst, src=lhs.broadcast(2, dst.shape[2]),
                                        predicate=rhs.view(nl.uint32).broadcast(3, dst.shape[3]))


def _same(cx, values, key):
    diff = cx.temp(*values.shape, nl.int32)
    _issue(cx, 'xor_rows', diff, values, key)
    zero = cx.binary('fill', values, 0)
    same = cx.binary('fill', values, 1)
    cx.issue('copy_if', same, zero, diff)
    cx.release(diff)
    cx.release(zero)
    return same


def _owners(cx, ids, valid):
    live = cx.binary('copy', valid)
    for index in range(ids.shape[0] - 1):
        count = ids.shape[0] - index - 1
        later = live.rows(index + 1, count)
        duplicate = _same(cx, ids.rows(index + 1, count), ids.rows(index, 1))
        cx.issue('mul_rows', duplicate, duplicate, live.rows(index, 1))
        zero = cx.binary('fill', later, 0)
        cx.issue('copy_if', later, zero, duplicate)
        cx.release(zero)
        cx.release(duplicate)
    return live


def _links(cx, labels, dynamic, groups):
    bodies = labels.shape[0]
    ordinal = cx.temp(bodies, 1, nl.int32)
    graph = cx.temp(bodies, bodies)
    assigned = cx.binary('ge', labels, 0)
    for index in range(bodies):
        row = ordinal.rows(index, 1)
        cx.issue('fill', row, row, index)
        same = _same(cx, labels, labels.rows(index, 1))
        cx.issue('mul', graph.cols(index), same, assigned)
        cx.release(same)
    cx.release(assigned)
    link = cx.temp(bodies, bodies)
    endpoints = []
    for group, (pairs, enabled) in enumerate(groups):
        for index in range(pairs.shape[0]):
            pair = pairs.rows(index, 1)
            left, right = (_same(cx, ordinal, pair.cols(side)) for side in range(2))
            for hit in (left, right):
                cx.issue('mul_rows', hit, hit, enabled.rows(index, 1))
            for start, end in ((left, right), (right, left)):
                _issue(cx, 'outer', link, start, end)
                cx.issue('add', graph, graph, link)
            if group == 0:
                endpoints.append((left, right))
            else:
                cx.release(left)
                cx.release(right)
    _issue(cx, 'outer', link, dynamic, dynamic)
    cx.issue('mul', graph, graph, link)
    cx.release(link)
    cx.release(ordinal)
    return graph, endpoints


def _response(cx, hits, fields):
    bodies = fields['dynamic'].shape[0]
    point, torque = (_math.emit_mat_t_vec(cx, fields['frame'], fields['impulse'].cols(offset, 3))
                     for offset in (0, 3))
    wrench, term = (cx.temp(bodies, 6) for _ in range(2))
    cx.issue('fill', wrench, wrench, 0)
    for side in range(2):
        moment = _math.emit_cross(cx, fields['arm'].cols(side * 3, 3), point)
        cx.issue('add', moment, moment, torque)
        for index, pair in enumerate(hits):
            hit = pair[side]
            cx.issue('fill', term, term, 0)
            for offset, source in ((0, moment), (3, point)):
                _issue(cx, 'expand_if', term.cols(offset, 3), source.rows(index, 1), hit)
            cx.issue('add' if side else 'sub', wrench, wrench, term)
            cx.release(hit)
        cx.release(moment)
    for tile in (point, torque, term):
        cx.release(tile)
    spin = _math.emit_mat_vec(cx, fields['inv_inertia'], wrench.cols(0, 3))
    cx.issue('copy', wrench.cols(0, 3), spin)
    cx.release(spin)
    for col in range(3, 6):
        cx.issue('mul', wrench.cols(col), wrench.cols(col), fields['inv_mass'])
    return wrench


def _masked(cx, source, mask):
    result = cx.binary('fill', source, 0)
    for col in range(source.shape[1]):
        cx.issue('copy_if', result.cols(col), source.cols(col), mask)
    return result


def _above(cx, vector, limit):
    scale = cx.binary('fill', limit, 1.)
    for op, boundary, factor in (('lt', 2.**-60, 2.**80), ('ge', 2.**60, 2.**-70)):
        extreme = cx.binary(op, limit, boundary)
        factor_tile = cx.binary('fill', limit, factor)
        cx.issue('copy_if', scale, factor_tile, extreme)
        cx.release(extreme)
        cx.release(factor_tile)
    scaled = cx.temp(*vector.shape)
    for col in range(3):
        cx.issue('mul_rows', scaled.cols(col), vector.cols(col), scale)
    squared = _math.emit_dot3(cx, scaled, scaled)
    cx.release(scaled)
    cx.issue('mul', scale, scale, limit)
    threshold = cx.binary('fill', squared, 1)
    cx.issue('mul_rows', threshold, threshold, scale)
    cx.release(scale)
    cx.issue('mul', threshold, threshold, threshold)
    cx.issue('greater', squared, squared, threshold)
    cx.release(threshold)
    return squared


def emit(cx):
    fields = cx.fields
    live = _owners(cx, fields['contact_id'], fields['valid'])
    dynamic = cx.binary('copy', fields['dynamic'])
    graph, hits = _links(cx, fields['body_island'], dynamic,
                         ((fields['body_id'], live), (fields['edges'], fields['edge_valid'])))
    cx.release(live)
    cx.release(dynamic)
    response = _response(cx, hits, fields)
    delta = _masked(cx, response, fields['dynamic'])
    cx.release(response)
    excited = _above(cx, delta.cols(0, 3), fields['angular_threshold'])
    linear = _above(cx, delta.cols(3, 3), fields['linear_threshold'])
    cx.issue('add', excited, excited, linear)
    cx.issue('ge', excited, excited, 1)
    cx.release(linear)
    wake = cx.binary('copy', excited)
    incoming = cx.temp(*graph.shape)
    total = cx.temp(*wake.shape)
    for _ in range(graph.shape[0] - 1):
        _issue(cx, 'scale_cols', incoming, graph, wake)
        cx.issue('sum_cols', total, incoming)
        cx.issue('add', wake, wake, total)
        cx.issue('ge', wake, wake, 1)
    for tile in (graph, incoming, total):
        cx.release(tile)
    sleeping = cx.binary('copy', fields['asleep'])
    first = cx.binary('mul', wake, sleeping)
    cx.issue('sub', sleeping, sleeping, first)
    timer = cx.binary('copy', fields['quiet_time'])
    zero = cx.binary('fill', timer, 0)
    cx.issue('copy_if', timer, zero, wake)
    cx.release(zero)
    fields.update(delta_cvel=delta, first_cvel=_masked(cx, delta, first), quiet_time=timer)
    for name, value in zip(('excited', 'wake', 'first', 'asleep'), (excited, wake, first, sleeping), strict=True):
        fields[name] = cx.temp(*value.shape, nl.int32)
        cx.issue('copy', fields[name], value)
        cx.release(value)


def build(m=None, G=1, *, nbody=None, nslot=1, nedge=1):
    if m is not None:
        return m.cache((__name__, G, nslot, nedge), lambda: build(G=G, nbody=m.nbody, nslot=nslot, nedge=nedge))
    if any(type(count) is not int or count < 1 for count in (nbody, nslot, nedge)):
        raise ValueError('expected positive body, contact and edge capacities')
    cx = _conv.Context(G)
    rows = (nbody,) * 6 + (nslot,) * 6 + (1, 1, nedge, nedge)
    widths = (1, 1, 1, 1, 1, 9, 2, 6, 9, 1, 1, 6, 1, 1, 2, 1)
    for name, count, width in zip(BINDING.reads, rows, widths, strict=True):
        cx.fields[name] = cx.temp(count, width, nl.int32 if name in _INT else nl.float32)
    emit(cx)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(body_island, dynamic, quiet_time, asleep, inv_mass, inv_inertia, body_id, arm, frame,
               contact_id, valid, impulse, linear_threshold, angular_threshold, edges, edge_valid):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (body_island, dynamic, quiet_time, asleep, inv_mass, inv_inertia, body_id, arm, frame,
                   contact_id, valid, impulse, linear_threshold, angular_threshold, edges, edge_valid)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=tiles[index])
            result.append(target)
        return tuple(result)

    types = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def run(body_island, dynamic, quiet_time, asleep, inv_mass, inv_inertia, body_id, arm, frame,
        contact_id, valid, impulse, linear_threshold, angular_threshold, *, edges=None, edge_valid=None):
    """Simulate an impulse wake frame. Empty link arrays use one disabled physical slot."""
    fields = locals().copy()
    nenv, nbody = body_island.shape
    if edges is None and edge_valid is None:
        fields['edges'] = np.zeros((nenv, 0, 2), np.int32)
        fields['edge_valid'] = np.zeros((nenv, 0), bool)
    elif edges is None or edge_valid is None:
        raise ValueError('expected both edges and edge_valid')
    for name in ('linear_threshold', 'angular_threshold'):
        limit = np.broadcast_to(np.asarray(fields[name], np.float32), (nenv,))
        if not all(0 <= item < np.inf for item in limit):
            raise ValueError('expected finite nonnegative thresholds')
        fields[name] = limit
    nslot, nedge = valid.shape[1], fields['edge_valid'].shape[1]
    tails = {'inv_inertia': (3, 3), 'body_id': (2,), 'arm': (2, 3), 'frame': (3, 3), 'impulse': (6,), 'edges': (2,)}
    counts = (nbody,) * 6 + (nslot,) * 6 + (None, None, nedge, nedge)
    for name, count in zip(BINDING.reads, counts, strict=True):
        value = fields[name]
        shape = (nenv,) if count is None else (nenv, count, *tails.get(name, ()))
        if value.shape != shape:
            raise ValueError(f'{name}: expected {shape}')
        if name in ('dynamic', 'asleep', 'valid', 'edge_valid'):
            if value.dtype != bool:
                raise ValueError(f'{name}: expected boolean mask')
        elif name in _INT:
            if value.dtype.kind not in 'iu' or (value.dtype != np.int32 and not all(
                    -2147483648 <= int(item) <= 2147483647 for item in value.flat)):
                raise ValueError(f'{name}: expected int32-compatible indices')
        elif value.dtype != np.float32:
            raise ValueError(f'{name}: expected float32')
        if count == 0:
            fields[name] = np.zeros((nenv, 1, *shape[2:]), value.dtype)
    for is_edge, pairs, enabled in ((False, body_id, valid), (True, edges, edge_valid)):
        if pairs is None:
            continue
        for env, slot in zip(*np.nonzero(enabled), strict=True):
            left, right = pairs[env, slot]
            if 0 <= left < nbody and 0 <= right < nbody:
                continue
            if is_edge or not any(valid[env, prev] and contact_id[env, prev] == contact_id[env, slot]
                                  for prev in range(slot)):
                raise ValueError('enabled endpoint out of range')
    kernel = build(nbody=max(1, nbody), nslot=max(1, nslot), nedge=max(1, nedge))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(SimpleNamespace(nenv=nenv, **fields))]
    result = []
    for index, name in enumerate(kernel.writes):
        tail = (max(1, nbody), 6) if name.endswith('cvel') else (max(1, nbody),)
        dtype = np.float32 if name.endswith('cvel') or name == 'quiet_time' else bool
        values = np.concatenate([batch[index] for batch in batches]) if batches else np.empty(0)
        result.append(values.reshape(-1, *tail)[:nenv, :nbody].astype(dtype, copy=False))
    return WakeResult(*result)
