"""Resident dynamic distance graph, stable greedy coloring and XPBD sweeps."""

from contextlib import contextmanager
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('pbd_dynamic_coloring',
                  ('position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'rest_length', 'compliance',
                   'endpoints', 'edge_id', 'constraint_valid', 'old_id', 'old_endpoints', 'old_multiplier'),
                  ('count', 'source_slot', 'conflicts', 'colors', 'overflow', 'migrated', 'history_id',
                   'history_endpoints', 'multiplier', 'predicted_position', 'position', 'velocity'))
_Frame = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


@dataclass(frozen=True)
class Model:
    particles: int
    capacity: int
    previous_capacity: int
    timestep: float
    iterations: int
    color_budget: int
    _kernels: dict = field(default_factory=dict, compare=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def _layout(model):
    nodes, edges, old = model.particles, model.capacity, model.previous_capacity
    return {
        'position': (nodes, 3), 'velocity': (nodes, 3), 'acceleration': (nodes, 3),
        'inv_mass': (nodes,), 'valid': (nodes,), 'rest_length': (edges,), 'compliance': (edges,),
        'endpoints': (edges, 2), 'edge_id': (edges,), 'constraint_valid': (edges,),
        'old_id': (old,), 'old_endpoints': (old, 2), 'old_multiplier': (old,), 'count': (),
        'source_slot': (edges,), 'conflicts': (edges, edges), 'colors': (edges,), 'overflow': (edges,),
        'migrated': (edges,), 'history_id': (edges,), 'history_endpoints': (edges, 2),
        'multiplier': (edges,), 'predicted_position': (nodes, 3),
    }


_INTEGER = ('valid', 'endpoints', 'edge_id', 'constraint_valid', 'old_id', 'old_endpoints', 'count',
            'source_slot', 'conflicts', 'colors', 'overflow', 'history_id', 'history_endpoints')


def bind(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance, endpoints, edge_id,
         valid, constraint_valid, iterations, color_budget, previous=None):
    """Bind raw slots and optional (IDs, ordered endpoints, multipliers) without building a graph."""
    env, nodes = inv_mass.shape
    edges = edge_id.shape[1]
    if previous is None:
        previous = (np.empty((env, 0), np.int32), np.empty((env, 0, 2), np.int32),
                    np.empty((env, 0), np.float32))
    model = Model(nodes, edges, previous[0].shape[1], float(np.float32(timestep)), iterations, color_budget)
    layout = _layout(model)
    inputs = (position, velocity, acceleration, inv_mass, valid, rest_length, compliance, endpoints,
              edge_id, constraint_valid, *previous)
    values = dict(zip(BINDING.reads, inputs, strict=True))
    for name, tail in layout.items():
        dtype = np.int32 if name in _INTEGER else np.float32
        if name not in values:
            values[name] = np.empty((env, *tail), dtype)
            continue
        array = values[name]
        if array.shape != (env, *tail):
            raise ValueError(f'invalid shape for {name}')
        if name in _INTEGER:
            if array.dtype.kind not in 'biu' or (array > 2147483647).any() or (array < -2147483648).any():
                raise ValueError(f'expected int32 range for {name}')
        elif array.dtype != np.float32:
            raise TypeError(f'expected float32 {name}')
    return model, _Frame(env, np.float32, **values)


def _execute(slots, ops):
    for op, dest, left, right in ops:
        dst = conv._view(slots, dest)
        src = conv._view(slots, left)
        if op == 'sum_edges':
            nisa.tensor_reduce(dst=dst, data=src, axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        elif op == 'eq_const':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'set_rows':
            nisa.tensor_copy_predicated(dst=dst, src=src.broadcast(2, dst.shape[2]),
                                        predicate=conv._view(slots, right).view(nl.uint32))
        elif op in ('id_eq', 'id_gt', 'row_eq'):
            other = conv._view(slots, right).broadcast(2, src.shape[2])
            if op == 'row_eq':
                nisa.tensor_tensor(dst=dst, data1=src, data2=other, op=nl.equal, engine=nisa.vector_engine)
            else:
                nisa.tensor_tensor(dst=dst, data1=src, data2=other, op=nl.greater if op == 'id_gt' else nl.equal,
                                   engine=nisa.engine.gpsimd)
        else:
            conv.execute_ops(slots, ((op, dest, left, right),))


def _op(cx, op, dst, left, right=None):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref() if isinstance(right, conv.Tile) else right))
    cx.instructions['GpSimd' if op.startswith('id_') else 'Vector'] += 1
    return dst


@contextmanager
def _scratch(cx):
    """Recycle only slots allocated inside a static emission scope."""
    first, free = len(cx.shapes), cx.free.copy()
    yield
    for index in sorted((free | set(range(first, len(cx.shapes)))) - cx.free):
        rows, width = cx.shapes[index][2:]
        cx.release(conv.Tile(index, 0, rows, 0, width))


def _fill(cx, rows, value=0., width=1):
    tile = cx.temp(rows, width)
    cx.issue('fill', tile, tile, value)
    return tile


def _equal(cx, tile, value):
    return _op(cx, 'row_eq' if isinstance(value, conv.Tile) else 'eq_const', cx.temp(*tile.shape), tile, value)


def _compact(cx, model, rest, compliance):
    fields, size = cx.fields, model.capacity
    pairs, ids = fields['history_endpoints'], fields['history_id']
    count, source = fields['count'], fields['source_slot']
    for tile in (pairs, ids, source):
        cx.issue('fill', tile, tile, -1)
    cx.issue('fill', count, count, 0)
    index = cx.temp(size, 1, nl.int32)
    for slot in range(size):
        cx.issue('fill', index.rows(slot, 1), index.rows(slot, 1), slot)
    keep = cx.binary('copy', fields['constraint_valid'])
    for side in range(2):
        present = cx.temp(size, 1, nl.int32)
        cx.issue('fill', present, present, 0)
        for node in range(model.particles):
            with _scratch(cx):
                hit = _equal(cx, fields['endpoints'].cols(side), node)
                _op(cx, 'set_rows', present, fields['valid'].rows(node, 1), hit)
        cx.issue('mul', keep, keep, present)
    for slot in range(size):
        with _scratch(cx):
            active = keep.rows(slot, 1)
            target = cx.binary('mul_rows', _equal(cx, index, count), active)
            for dst, src in ((source, index), (ids, fields['edge_id']), (rest, fields['rest_length']),
                             (compliance, fields['compliance']), (pairs.cols(0), fields['endpoints'].cols(0)),
                             (pairs.cols(1), fields['endpoints'].cols(1))):
                _op(cx, 'set_rows', dst, src.rows(slot, 1), target)
            cx.issue('add', count, count, active)
    return cx.binary('ge', source, 0.)


def _history_and_rank(cx, model, live):
    fields, size = cx.fields, model.capacity
    ids, pairs = fields['history_id'], fields['history_endpoints']
    migrated = fields['migrated']
    cx.issue('fill', migrated, migrated, 0.)
    for slot in range(model.previous_capacity):
        with _scratch(cx):
            match = _op(cx, 'id_eq', cx.temp(size, 1, nl.int32), ids, fields['old_id'].rows(slot, 1))
            mask = cx.binary('mul', live, match)
            for side in range(2):
                same = _equal(cx, pairs.cols(side), fields['old_endpoints'].rows(slot, 1).cols(side))
                cx.issue('mul', mask, mask, same)
            _op(cx, 'set_rows', migrated, fields['old_multiplier'].rows(slot, 1), mask)
    cx.issue('copy', fields['multiplier'], migrated)
    rank = _fill(cx, size)
    for slot in range(size):
        with _scratch(cx):
            lower = _op(cx, 'id_gt', cx.temp(size, 1, nl.int32), ids, ids.rows(slot, 1))
            cx.issue('add', rank, rank, cx.binary('mul_rows', lower, live.rows(slot, 1)))
    return cx.select(live, rank, -1.)


def _graph(cx, model, moving):
    fields, size = cx.fields, model.capacity
    pairs, graph = fields['history_endpoints'], cx.temp(size, size)
    response = _fill(cx, size)
    incidence = []
    cx.issue('fill', graph, graph, 0)
    for node in range(model.particles):
        ends = [_equal(cx, pairs.cols(side), node) for side in range(2)]
        sign = cx.binary('sub', *ends)
        mass = cx.select(moving.rows(node, 1), fields['inv_mass'].rows(node, 1), 0.)
        incidence.append((sign, cx.binary('mul_rows', sign, mass)))
        hit = cx.binary('add', *ends)
        cx.issue('add', response, response, cx.binary('mul_rows', hit, mass))
        write = cx.binary('mul_rows', hit, moving.rows(node, 1))
        for slot in range(size):
            column = graph.cols(slot)
            shared = cx.binary('mul_rows', write, write.rows(slot, 1))
            cx.issue('copy_if', column, write, shared)
            cx.release(shared)
    for slot in range(size):
        diagonal = graph.rows(slot, 1).cols(slot)
        cx.issue('fill', diagonal, diagonal, 0)
    cx.issue('copy', fields['conflicts'], graph)
    return incidence, response


def _color(cx, model, rank):
    size, budget = model.capacity, min(model.capacity, model.color_budget)
    graph, colors = cx.fields['conflicts'], cx.temp(size, 1)
    cx.issue('fill', colors, colors, -1)
    spill = _fill(cx, 1, budget)
    for order in range(size):
        with _scratch(cx):
            selected = _equal(cx, rank, order)
            neighbors = _fill(cx, size)
            for slot in range(size):
                term = cx.binary('mul_rows', graph.cols(slot), selected.rows(slot, 1))
                cx.issue('add', neighbors, neighbors, term)
                cx.release(term)
            choice = cx.binary('copy', spill)
            for color in reversed(range(budget)):
                used = cx.binary('mul', neighbors, _equal(cx, colors, color))
                hits = _op(cx, 'sum_edges', cx.temp(1, 1), used)
                cx.issue('copy_if', choice, _fill(cx, 1, color), _equal(cx, hits, 0))
            _op(cx, 'set_rows', colors, choice, selected)
            overflow = cx.binary('ge', choice, budget)
            cx.issue('add', spill, spill, overflow)
    cx.issue('copy', cx.fields['colors'], colors)
    cx.issue('ge', cx.fields['overflow'], colors, budget)


def _project(cx, model, incidence, response, rest, alpha, projected, color):
    size = model.capacity
    delta = _fill(cx, size, width=3)
    for node, (sign, _) in enumerate(incidence):
        for axis in range(3):
            term = cx.binary('mul_rows', sign, projected.rows(node, 1).cols(axis))
            cx.issue('add', delta.cols(axis), delta.cols(axis), term)
            cx.release(term)
    length = _normalize(cx, delta)
    selected = _equal(cx, cx.fields['colors'], color)
    zero = _fill(cx, size)
    for value in (length, response):
        cx.issue('mul', selected, selected, cx.binary('greater', value, zero))
    multiplier = cx.fields['multiplier']
    error = cx.binary('sub', length, rest)
    cx.issue('add', error, error, cx.binary('mul', alpha, multiplier))
    divisor = cx.select(selected, cx.binary('add', response, alpha), 1.)
    change = emit_div(cx, cx.binary('neg', error), divisor)
    change = cx.select(selected, change, 0.)
    cx.issue('add', multiplier, multiplier, change)
    for axis in range(3):
        shift = cx.binary('mul', delta.cols(axis), change)
        for node, (_, weight) in enumerate(incidence):
            target = projected.rows(node, 1).cols(axis)
            with _scratch(cx):
                total = _op(cx, 'sum_edges', cx.temp(1, 1), cx.binary('mul', weight, shift))
                cx.issue('add', target, target, total)


def emit(cx, model, constants):
    fields, size, dt = cx.fields, model.capacity, model.timestep
    mass, valid = fields['inv_mass'], fields['valid']
    moving = cx.select(valid, cx.binary('greater', mass, _fill(cx, model.particles)), 0.)
    predicted = fields['predicted_position']
    step = cx.binary('scale', fields['acceleration'], dt)
    cx.issue('add', step, step, fields['velocity'])
    cx.issue('scale', step, step, dt)
    cx.issue('add', step, step, fields['position'])
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), fields['position'].cols(axis), valid)
        cx.issue('copy_if', predicted.cols(axis), step.cols(axis), moving)
    projected = cx.binary('copy', predicted)
    if size:
        rest, compliance = _fill(cx, size), _fill(cx, size)
        live = _compact(cx, model, rest, compliance)
        rank = _history_and_rank(cx, model, live)
        incidence, response = _graph(cx, model, moving)
        _color(cx, model, rank)
        alpha = emit_div(cx, compliance, _fill(cx, size, float(np.float32(dt) ** 2)))
        for _ in range(model.iterations):
            for color in range(size):
                with _scratch(cx):
                    _project(cx, model, incidence, response, rest, alpha, projected, color)
    else:
        cx.issue('fill', fields['count'], fields['count'], 0)
    velocity = emit_div(cx, cx.binary('sub', projected, fields['position']), _fill(cx, model.particles, dt, 3))
    cx.issue('fill', fields['velocity'], fields['velocity'], 0.)
    for axis in range(3):
        cx.issue('copy_if', fields['velocity'].cols(axis), velocity.cols(axis), moving)
    cx.issue('copy', fields['position'], projected)


def build(m, G=1):
    if m.particles < 1 or min(m.capacity, m.previous_capacity) < 0 or not np.isfinite(m.timestep) or m.timestep <= 0:
        raise ValueError('expected particles, nonnegative capacities and finite positive timestep')
    if any(type(value) is not int or value < 0 for value in (m.iterations, m.color_budget)):
        raise ValueError('expected nonnegative integer iterations and color budget')
    cx = conv.Context(G)
    for name, tail in _layout(m).items():
        if 0 in tail or (not m.capacity and name.startswith('old_')):
            continue
        rows, width = (tail + (1, 1))[:2]
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    reads = tuple(name for name in BINDING.reads if name in cx.fields)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] = len(reads) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition')

    @nki.jit
    def coloring(position, velocity, acceleration, inv_mass, valid, rest_length=None, compliance=None, endpoints=None,
                 edge_id=None, constraint_valid=None, old_id=None, old_endpoints=None, old_multiplier=None):
        args = (position, velocity, acceleration, inv_mass, valid, rest_length, compliance, endpoints,
                edge_id, constraint_valid, old_id, old_endpoints, old_multiplier)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        if len(outputs) == 4:
            return result[0], result[1], result[2], result[3]
        return (result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7],
                result[8], result[9], result[10], result[11])

    inputs = tuple(np.int32 if name in _INTEGER else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       coloring, shapes[:len(inputs)], inputs, reads, writes)
