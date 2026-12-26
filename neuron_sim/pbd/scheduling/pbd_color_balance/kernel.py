"""Resident, work-balanced hard PBD sweeps with original-slot history."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.pbd.core.pbd_area_step.kernel import _geometry, _predict, _vector_recip
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.pbd.scheduling.pbd_dynamic_coloring.kernel import _equal, _execute, _fill, _op, _scratch
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('pbd_color_balance',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'rest',
                   'constraint_valid', 'workload'),
                  ('predicted_position', 'position', 'velocity', 'load', 'offsets', 'source_slot',
                   'multiplier', 'solved', 'executions', 'errors'))
_Frame = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_INTEGER = {'valid', 'constraint_valid', 'workload', 'load', 'offsets', 'source_slot', 'solved', 'executions', 'errors'}
_BASE = 1 << 22


class ColorPlan(NamedTuple):
    colors: np.ndarray
    load: np.ndarray
    offsets: np.ndarray
    source_slot: np.ndarray


class BalancedStep(NamedTuple):
    plan: ColorPlan
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    solved: np.ndarray
    executions: np.ndarray


@dataclass(frozen=True)
class Model:
    particles: int
    topology: tuple
    colors: np.ndarray
    groups: tuple
    iterations: int
    batches: int
    _kernels: dict = field(default_factory=dict, compare=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def _layout(model):
    nodes, count = model.particles, len(model.topology)
    groups, batches = len(model.groups), model.batches
    return dict(timestep=(1, 3), position=(nodes, 3), velocity=(nodes, 3), acceleration=(nodes, 3),
                inv_mass=(nodes,), valid=(nodes,), rest=(count,), constraint_valid=(count,), workload=(count, 3),
                predicted_position=(nodes, 3), load=(groups, batches, 3), offsets=(groups, batches + 1),
                source_slot=(count,), multiplier=(count,), solved=(count,), executions=(count,),
                errors=(2 if count else 0,))


def bind(timestep, position, velocity, acceleration, inv_mass, valid, endpoints, rest_length, triangles, rest_area,
         colors, constraint_valid, iterations, workload, batch_count):
    """Bind static topology and pack raw integer weights as little-endian base-2**22 digits."""
    env, nodes = inv_mass.shape
    for value, minimum in ((iterations, 0), (batch_count, 1)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
            raise ValueError('expected nonnegative iterations and positive batch count')
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0 or not nodes:
        raise ValueError('expected particles and a positive finite timestep')
    for width, indices, rest in ((2, endpoints, rest_length), (3, triangles, rest_area)):
        if (indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu'
                or np.any(indices < 0) or np.any(indices >= nodes) or np.any(np.diff(np.sort(indices), axis=1) == 0)):
            raise ValueError('expected distinct in-range node indices')
        if rest.shape != (env, len(indices)) or rest.dtype != np.float32:
            raise ValueError('expected float32 targets per environment')
    topology = tuple(tuple(map(int, row)) for row in (*endpoints, *triangles))
    count = len(topology)
    if colors.shape != (count,) or colors.dtype.kind not in 'iu' or np.any(colors < 0):
        raise ValueError('expected nonnegative integer colors')
    labels = np.unique(colors)
    groups = tuple(tuple(map(int, np.flatnonzero(colors == label))) for label in labels)
    model = Model(nodes, topology, labels, groups, int(iterations), int(batch_count))
    if workload.shape not in ((count,), (env, count)) or workload.dtype.kind not in 'iu' or np.any(workload < 0):
        raise ValueError('expected nonnegative integer work per constraint')
    work = np.broadcast_to(workload, (env, count)).astype(np.uint64)
    digits = np.stack([(work >> shift) & (_BASE - 1) for shift in (0, 22, 44)], axis=-1).astype(np.int32)
    values = dict(timestep=np.full((env, 1, 3), step, np.float32), position=position, velocity=velocity,
                  acceleration=acceleration, inv_mass=inv_mass, valid=valid,
                  rest=np.concatenate((rest_length, rest_area), 1),
                  constraint_valid=constraint_valid, workload=digits)
    for name, tail in _layout(model).items():
        if name not in values:
            values[name] = np.empty((env, *tail), np.int32 if name in _INTEGER else np.float32)
        array = values[name]
        if array.shape != (env, *tail):
            raise ValueError(f'invalid shape for {name}')
        if name in ('valid', 'constraint_valid'):
            if array.dtype != np.bool_:
                raise TypeError(f'expected boolean {name}')
        elif name not in _INTEGER and array.dtype != np.float32:
            raise TypeError(f'expected float32 {name}')
    if not np.all(np.isfinite(inv_mass[valid]) & (inv_mass[valid] >= 0)):
        raise ValueError('invalid inverse mass')
    return model, _Frame(env, np.float32, **values)


def unpack(model, frame):
    if model.topology and frame.errors[:, 0].any():
        raise ValueError('active constraints require finite nonnegative rest values')
    if model.topology and frame.errors[:, 1].any():
        raise ValueError('conflicting writable particle in color')
    low, middle, high = np.moveaxis(frame.load.astype(np.int64), -1, 0)
    if np.any(high >= 1 << 19):
        raise ValueError('batch load exceeds int64')
    load = low + (middle << 22) + (high << 44)
    plan = ColorPlan(model.colors, load, frame.offsets.astype(np.intp), frame.source_slot.astype(np.intp))
    return BalancedStep(plan, frame.predicted_position, frame.position, frame.velocity, frame.multiplier,
                        frame.solved.astype(bool), frame.executions.astype(np.intp))


def pbd_color_balance(*args, **kwargs):
    model, frame = bind(*args, **kwargs)
    return unpack(model, conv.run_segment(model, frame, BINDING.segment)[0])


def _indices(cx, values):
    result = cx.temp(len(values), 1)
    for index, value in enumerate(values):
        row = result.rows(index, 1)
        cx.issue('fill', row, row, value)
    return result


def _choose(cx, eligible, digits, indices, largest):
    """Lexicographic top-one, narrowing ties from the high digit to the index."""
    candidates = eligible
    for column in (2, 1, 0, -1):
        key = indices if column == -1 else digits.cols(column)
        if largest and column != -1:
            key = cx.binary('scale', key, -1.)
        masked = cx.select(candidates, key, float(1 << 24))
        best = _op(cx, 'min_rows', cx.temp(1, 1), masked)
        candidates = cx.binary('mul', candidates, _equal(cx, key, best))
    return candidates, best


def _assign(cx, work, available, ids, batches, totals, records, owners):
    chosen, slot = _choose(cx, available, work, ids, True)
    cx.issue('sub', available, available, chosen)
    lightest, batch = _choose(cx, _fill(cx, batches.shape[0], 1.), totals, batches, False)
    _op(cx, 'set_rows', owners, batch, chosen)
    cx.issue('copy', records.cols(0), slot)
    cx.issue('copy', records.cols(1), batch)
    carry = None
    for column in range(3):
        digit = cx.binary('mul', chosen, work.cols(column))
        value = _op(cx, 'sum_edges', cx.temp(1, 1), digit)
        total = totals.cols(column)
        cx.issue('add', total, total, cx.binary('mul_rows', lightest, value))
        if carry is not None:
            cx.issue('add', total, total, carry)
        if column < 2:
            carry = cx.binary('ge', total, float(_BASE))
            cx.issue('sub', total, total, cx.binary('scale', carry, float(_BASE)))
        else:
            cx.issue('copy_if', total, _fill(cx, total.shape[0], 2.**19), cx.binary('ge', total, 2.**19))


def _validate_group(cx, model, slots, available, dynamic, errors):
    rest = conv.gather_static(cx, cx.fields['rest'], slots)
    valid = cx.binary('mul', cx.binary('ge', rest, 0.), cx.binary('lt', rest, float('inf')))
    bad = cx.binary('mul', available, _equal(cx, valid, 0.))
    invalid = errors.rows(0, 1)
    cx.issue('add', invalid, invalid, _op(cx, 'sum_edges', cx.temp(1, 1), bad))
    writers = {}
    for local, slot in enumerate(slots):
        for node in model.topology[slot]:
            writers.setdefault(node, []).append(local)
    conflicts = errors.rows(1, 1)
    for node, rows in writers.items():
        if len(rows) > 1:
            count = _op(cx, 'sum_edges', cx.temp(1, 1), conv.gather_static(cx, available, rows))
            shared = cx.binary('mul', cx.binary('ge', count, 2.), dynamic.rows(node, 1))
            cx.issue('add', conflicts, conflicts, shared)


def _plan(cx, model, dynamic):
    fields, count = cx.fields, len(model.topology)
    owners = _fill(cx, count, -1.)
    source = _fill(cx, count, -1.)
    cursor = _fill(cx, 1)
    errors = _fill(cx, 2)
    indices = _indices(cx, range(count))
    batches = _indices(cx, range(model.batches))
    for group, slots in enumerate(model.groups):
        with _scratch(cx):
            ids = _indices(cx, slots)
            available = conv.gather_static(cx, fields['constraint_valid'], slots)
            for local, slot in enumerate(slots):
                active = available.rows(local, 1)
                for node in model.topology[slot]:
                    cx.issue('mul', active, active, fields['valid'].rows(node, 1))
            with _scratch(cx):
                _validate_group(cx, model, slots, available, dynamic, errors)
            work = conv.gather_static(cx, fields['workload'], slots)
            totals = _fill(cx, model.batches, width=3)
            records = cx.temp(len(slots), 2)
            assigned = _fill(cx, len(slots), -1.)
            for rank in range(len(slots)):
                with _scratch(cx):
                    _assign(cx, work, available, ids, batches, totals, records.rows(rank, 1), assigned)
            conv.scatter_static(cx, owners, slots, assigned)
            cx.issue('copy', fields['load'].rows(group * model.batches, model.batches), totals)
            offsets = fields['offsets'].rows(group * (model.batches + 1), model.batches + 1)
            cx.issue('copy', offsets.rows(0, 1), cursor)
            for batch in range(model.batches):
                for rank in range(len(slots)):
                    with _scratch(cx):
                        record = records.rows(rank, 1)
                        slot = record.cols(0)
                        member = cx.binary('mul', _equal(cx, record.cols(1), batch), cx.binary('lt', slot, count))
                        hit = cx.binary('mul_rows', _equal(cx, indices, cursor), member)
                        _op(cx, 'set_rows', source, slot, hit)
                        cx.issue('add', cursor, cursor, member)
                cx.issue('copy', offsets.rows(batch + 1, 1), cursor)
    cx.issue('copy', fields['source_slot'], source)
    cx.issue('copy', fields['errors'], errors)
    return owners


def _project(cx, model, slots, owners, mass):
    fields = cx.fields
    corners = tuple(zip(*(model.topology[slot] for slot in slots), strict=True))
    points = [conv.gather_static(cx, fields['position'], nodes) for nodes in corners]
    weights = [conv.gather_static(cx, mass, nodes) for nodes in corners]
    if len(corners) == 2:
        delta = cx.binary('sub', points[1], points[0])
        value = _normalize(cx, delta)
        gradients = (cx.binary('neg', delta), delta)
        response = cx.binary('add', *weights)
    else:
        value, gradients = _geometry(cx, points)
        response = _fill(cx, len(slots))
        for gradient, weight in zip(gradients, weights, strict=True):
            norm = emit_dot3(cx, gradient, gradient)
            cx.issue('add', response, response, cx.binary('mul', weight, norm))
    zero = _fill(cx, len(slots))
    responsive = cx.binary('mul', cx.binary('greater', value, zero), cx.binary('greater', response, zero))
    residual = cx.binary('sub', conv.gather_static(cx, fields['rest'], slots), value)
    change = emit_div(cx, residual, cx.select(responsive, response, 1.), seed=_vector_recip, steps=0)
    assigned = conv.gather_static(cx, owners, slots)
    history = conv.gather_static(cx, fields['multiplier'], slots)
    visits = conv.gather_static(cx, fields['executions'], slots)
    solved = _fill(cx, len(slots))
    for batch in range(model.batches):
        with _scratch(cx):
            selected = _equal(cx, assigned, batch)
            active = cx.binary('mul', selected, responsive)
            increment = cx.select(active, change, 0.)
            cx.issue('add', history, history, increment)
            cx.issue('add', visits, visits, selected)
            cx.issue('add', solved, solved, active)
            for nodes, weight, gradient, point in zip(corners, weights, gradients, points, strict=True):
                share = cx.binary('mul', weight, increment)
                write = cx.binary('mul', active, cx.binary('greater', weight, zero))
                correction = cx.temp(len(slots), 3)
                for axis in range(3):
                    cx.issue('mul', correction.cols(axis), gradient.cols(axis), share)
                updated = cx.binary('add', point, correction)
                for local, node in enumerate(nodes):
                    target = fields['position'].rows(node, 1)
                    for axis in range(3):
                        cx.issue('copy_if', target.cols(axis), updated.rows(local, 1).cols(axis), write.rows(local, 1))
    for name, tile in (('multiplier', history), ('executions', visits), ('solved', solved)):
        conv.scatter_static(cx, fields[name], slots, tile)


def emit(cx, model, constants):
    fields = cx.fields
    original = cx.binary('copy', fields['position'])
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    dynamic = cx.binary('greater', mass, _fill(cx, model.particles))
    _predict(cx, dynamic)
    cx.issue('copy', fields['position'], fields['predicted_position'])
    if model.topology:
        for name in ('multiplier', 'executions', 'solved'):
            cx.issue('fill', fields[name], fields[name], 0)
        owners = _plan(cx, model, dynamic)
        for _ in range(model.iterations):
            for group in model.groups:
                for width in (2, 3):
                    slots = tuple(slot for slot in group if len(model.topology[slot]) == width)
                    if slots:
                        with _scratch(cx):
                            _project(cx, model, slots, owners, mass)
    step = _fill(cx, model.particles, 1., 3)
    cx.issue('mul_rows', step, step, fields['timestep'])
    velocity = emit_div(cx, cx.binary('sub', fields['position'], original), step, seed=_vector_recip, steps=0)
    cx.issue('fill', fields['velocity'], fields['velocity'], 0.)
    for axis in range(3):
        cx.issue('copy_if', fields['velocity'].cols(axis), velocity.cols(axis), dynamic)


def build(m, G=1):
    cx = conv.Context(G)
    for name, tail in _layout(m).items():
        if 0 not in tail:
            width = 3 if len(tail) > 1 and name != 'offsets' else 1
            cx.fields[name] = cx.temp(int(np.prod(tail)) // width, width,
                                      nl.int32 if name in _INTEGER else nl.float32)
    emit(cx, m, ())
    reads = tuple(name for name in BINDING.reads if name in cx.fields)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(reads) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition')

    @nki.jit
    def balance(timestep, position, velocity, acceleration, inv_mass, valid, rest=None, constraint_valid=None,
                workload=None):
        args = (timestep, position, velocity, acceleration, inv_mass, valid, rest, constraint_valid, workload)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        for op, dest, left, right in ops:
            if op == 'min_rows':
                nisa.tensor_reduce(dst=conv._view(slots, dest), data=conv._view(slots, left),
                                   op=nl.min, axis=(2, 3), engine=nisa.vector_engine)
            else:
                _execute(slots, ((op, dest, left, right),))
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        if len(outputs) == 3:
            return result[0], result[1], result[2]
        return (result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7],
                result[8], result[9])

    inputs = tuple(np.int32 if name in _INTEGER else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       balance, shapes[:len(reads)], inputs, reads, writes)
