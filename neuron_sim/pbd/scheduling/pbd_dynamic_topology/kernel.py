"""Resident dynamic PBD frame. Slots, ordered keys and history are runtime inputs."""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_dynamic_topology',
                  ('position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'keys', 'constraint_valid',
                   'rest_length', 'compliance', 'old_keys', 'old_multiplier'),
                  ('count', 'source_slot', 'node_offsets', 'incident_edges', 'migrated', 'compact_keys',
                   'multiplier', 'predicted_position', 'projected_position', 'recovered_velocity'))


class Model(NamedTuple):
    particles: int
    capacity: int
    iterations: int
    timestep: float


class EdgeHistory(NamedTuple):
    edge_id: np.ndarray
    endpoints: np.ndarray
    multiplier: np.ndarray


class DynamicTopologyStep(NamedTuple):
    count: np.ndarray
    source_slot: np.ndarray
    node_offsets: np.ndarray
    incident_edges: np.ndarray
    migrated: np.ndarray
    history: EdgeHistory
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


@contextmanager
def _scratch(cx):
    live = set(range(len(cx.shapes))) - cx.free
    yield
    for slot in set(range(len(cx.shapes))) - cx.free - live:
        _, _, rows, width = cx.shapes[slot]
        cx.release(conv.Tile(slot, 0, rows, 0, width))


def _equal(cx, tile, index):
    diff = cx.binary('offset', tile, -float(index))
    cx.issue('abs', diff, diff)
    cx.issue('lt', diff, diff, 0.5)
    return diff


def _put(cx, dst, src, mask):
    for col in range(dst.shape[1]):
        cx.issue('copy_if', dst.cols(col), src.cols(col), mask)


def _compact(cx, model, rest, alpha):
    fields = cx.fields
    count = fields['count']
    for tile, value in ((count, 0.), (rest, 0.), (alpha, 0.), (fields['source_slot'], -1.),
                        (fields['compact_keys'], -1.), (fields['migrated'], 0.)):
        cx.issue('fill', tile, tile, value)
    for slot in range(model.capacity):
        with _scratch(cx):
            key = fields['keys'].rows(slot, 1)
            keep = fields['constraint_valid'].rows(slot, 1)
            for side in (3, 4):
                valid = cx.binary('fill', count, 0.)
                for node in range(model.particles):
                    match = _equal(cx, key.cols(side), node)
                    cx.issue('copy_if', valid, fields['valid'].rows(node, 1), match)
                    cx.release(match)
                keep = cx.binary('mul', keep, valid)
            source = cx.binary('fill', count, float(slot))
            for edge in range(slot + 1):
                selected = _equal(cx, count, edge)
                cx.issue('mul', selected, selected, keep)
                _put(cx, fields['compact_keys'].rows(edge, 1), key, selected)
                for target, value in ((fields['source_slot'], source), (rest, fields['rest_length'].rows(slot, 1)),
                                      (alpha, fields['compliance'].rows(slot, 1))):
                    cx.issue('copy_if', target.rows(edge, 1), value, selected)
                cx.release(selected)
            cx.issue('add', count, count, keep)
    for edge in range(model.capacity):
        key = fields['compact_keys'].rows(edge, 1)
        for old in range(model.capacity):
            with _scratch(cx):
                diff = cx.binary('sub', key, fields['old_keys'].rows(old, 1))
                cx.issue('abs', diff, diff)
                match = cx.temp(1, 1)
                cx.issue('sum_cols', match, diff)
                cx.issue('lt', match, match, 0.5)
                cx.issue('mul', match, match, cx.binary('ge', key.cols(0), 0.))
                cx.issue('copy_if', fields['migrated'].rows(edge, 1), fields['old_multiplier'].rows(old, 1), match)
    cx.issue('copy', fields['multiplier'], fields['migrated'])


def _adjacency(cx, model):
    offsets, incident = cx.fields['node_offsets'], cx.fields['incident_edges']
    cursor = cx.temp(1, 1)
    indices = cx.temp(*incident.shape)
    for dest in range(2 * model.capacity):
        cx.issue('fill', indices.rows(dest, 1), indices.rows(dest, 1), float(dest))
    ones = cx.binary('fill', indices, 1.)
    cx.issue('fill', cursor, cursor, 0.)
    cx.issue('fill', incident, incident, -1.)
    cx.issue('copy', offsets.rows(0, 1), cursor)
    for node in range(model.particles):
        for edge in range(model.capacity):
            with _scratch(cx):
                index = cx.binary('fill', incident, float(edge))
                for side in (3, 4):
                    hit = _equal(cx, cx.fields['compact_keys'].rows(edge, 1).cols(side), node)
                    selected = cx.binary('mul_rows', ones, cursor)
                    cx.issue('sub', selected, selected, indices)
                    cx.issue('abs', selected, selected)
                    cx.issue('lt', selected, selected, 0.5)
                    cx.issue('mul_rows', selected, selected, hit)
                    cx.issue('copy_if', incident, index, selected)
                    cx.issue('add', cursor, cursor, hit)
        cx.issue('copy', offsets.rows(node + 1, 1), cursor)
    cx.release(cursor)
    cx.release(indices)
    cx.release(ones)


def _project(cx, model, edge, rest, alpha):
    fields = cx.fields
    points = fields['projected_position']
    key = fields['compact_keys'].rows(edge, 1)
    masks, coords, weights = [], [], []
    for side in (3, 4):
        matches = [_equal(cx, key.cols(side), node) for node in range(model.particles)]
        masks.append(matches)
        for table, gathered in ((points, coords), (fields['inv_mass'], weights)):
            value = cx.temp(1, table.shape[1])
            cx.issue('fill', value, value, 0.)
            for node, mask in enumerate(matches):
                _put(cx, value, table.rows(node, 1), mask)
            gathered.append(value)
    direction = cx.binary('sub', *coords)
    length = _normalize(cx, direction)
    weight = cx.binary('add', *weights)
    zero = cx.binary('fill', weight, 0.)
    solve = cx.binary('mul', cx.binary('greater', length, zero), cx.binary('greater', weight, zero))
    multiplier = fields['multiplier'].rows(edge, 1)
    scaled = alpha.rows(edge, 1)
    residual = cx.binary('sub', length, rest.rows(edge, 1))
    cx.issue('add', residual, residual, cx.binary('mul', scaled, multiplier))
    divisor = cx.select(solve, cx.binary('add', weight, scaled), 1.)
    change = emit_div(cx, cx.binary('neg', residual), divisor)
    cx.issue('copy_if', multiplier, cx.binary('add', multiplier, change), solve)
    for axis in range(3):
        component = direction.cols(axis)
        cx.issue('mul', component, component, change)
    for side, operation in enumerate(('add', 'sub')):
        moving = cx.binary('mul', solve, cx.binary('greater', weights[side], zero))
        for axis in range(3):
            coord = coords[side].cols(axis)
            cx.issue(operation, coord, coord, cx.binary('mul', direction.cols(axis), weights[side]))
        for node, mask in enumerate(masks[side]):
            cx.issue('mul', mask, mask, moving)
            _put(cx, points.rows(node, 1), coords[side], mask)


def _advance(cx, model):
    fields = cx.fields
    step = float(np.float32(model.timestep))
    rest, alpha = (cx.temp(model.capacity, 1) for _ in range(2))
    _compact(cx, model, rest, alpha)
    _adjacency(cx, model)
    with _scratch(cx):
        square = cx.binary('fill', alpha, float(np.float32(step * step)))
        cx.issue('copy', alpha, emit_div(cx, alpha, square))
    mass = fields['inv_mass']
    positive = cx.binary('greater', mass, cx.binary('fill', mass, 0.))
    moving = cx.select(fields['valid'], positive, 0.)
    predicted = fields['predicted_position']
    points = fields['projected_position']
    with _scratch(cx):
        advance = cx.binary('scale', fields['acceleration'], step)
        cx.issue('add', advance, advance, fields['velocity'])
        cx.issue('scale', advance, advance, step)
        cx.issue('add', advance, advance, fields['position'])
        cx.issue('fill', predicted, predicted, 0.)
        _put(cx, predicted, fields['position'], fields['valid'])
        _put(cx, predicted, advance, moving)
        cx.issue('copy', points, predicted)
    for _ in range(model.iterations):
        for edge in range(model.capacity):
            with _scratch(cx):
                _project(cx, model, edge, rest, alpha)
    displacement = cx.binary('sub', points, fields['position'])
    speed = emit_div(cx, displacement, cx.binary('fill', displacement, step))
    output = fields['recovered_velocity']
    cx.issue('fill', output, output, 0.)
    _put(cx, output, speed, moving)


def emit(cx, model, constants):
    with _scratch(cx):
        _advance(cx, model)


def build(m, G=1):
    particles, capacity, iterations, step = m
    if min(particles, capacity) < 1 or iterations < 0 or not np.isfinite(step) or step <= 0:
        raise ValueError('invalid PBD frame dimensions, iterations or timestep')
    cx = conv.Context(G)
    vector, scalar, slot, key = (particles, 3), (particles, 1), (capacity, 1), (capacity, 5)
    layout = (vector, vector, vector, scalar, scalar, key, slot, slot, slot, key, slot,
              (1, 1), slot, (particles + 1, 1), (2 * capacity, 1), slot, key, slot, vector, vector, vector)
    for name, shape in zip((*BINDING.reads, *BINDING.writes), layout, strict=True):
        cx.fields[name] = cx.temp(*shape)
    emit(cx, Model(*m), ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(layout)

    @nki.jit
    def frame(position, velocity, acceleration, inv_mass, valid, keys, constraint_valid, rest_length,
              compliance, old_keys, old_multiplier):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((position, velocity, acceleration, inv_mass, valid, keys, constraint_valid,
                                       rest_length, compliance, old_keys, old_multiplier)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return (result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7],
                result[8], result[9])

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       frame, shapes[:len(BINDING.reads)])


def _keys(ids, endpoints):
    wide = ids.astype(np.int64, copy=False)
    return np.stack((wide & 0x1fffff, (wide >> 21) & 0x1fffff, wide >> 42,
                     endpoints[..., 0], endpoints[..., 1]), axis=-1).astype(np.float32)


def _check_ids(ids, enabled):
    if ids.dtype.kind != 'i' or (ids[enabled] < 0).any():
        raise ValueError('expected nonnegative signed integer edge IDs')
    for row, active in zip(ids, enabled, strict=True):
        identities = row[active]
        if len(set(identities)) != len(identities):
            raise ValueError('duplicate edge ID in environment')


def bind(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance, endpoints, edge_id,
         valid, constraint_valid, iterations, previous=None):
    nenv, particles = valid.shape
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if np.ndim(timestep) or not np.isfinite(np.float32(timestep)) or np.float32(timestep) <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    real = (position, velocity, acceleration, inv_mass, rest_length, compliance)
    if any(array.dtype != np.float32 for array in real):
        raise TypeError('PBD kernel requires float32 inputs')
    if (any(array.shape != (nenv, particles, 3) for array in (position, velocity, acceleration))
            or valid.dtype != np.bool_ or inv_mass.shape != valid.shape or not (inv_mass[valid] >= 0).all()):
        raise ValueError('invalid particle vectors, validity or inverse masses')
    if (edge_id.ndim != 2 or edge_id.shape[0] != nenv or endpoints.shape != edge_id.shape + (2,)
            or endpoints.dtype.kind not in 'iu' or constraint_valid.dtype != np.bool_
            or any(array.shape != edge_id.shape for array in (constraint_valid, rest_length, compliance))):
        raise ValueError('invalid edge arrays')
    _check_ids(edge_id, constraint_valid)
    active_pairs = endpoints[constraint_valid]
    if (active_pairs < 0).any() or (active_pairs >= particles).any():
        raise ValueError('particle index out of range')
    for values in (rest_length, compliance):
        bad = constraint_valid & (~np.isfinite(values) | (values < 0))
        if bad.any():
            env, slot = np.nonzero(bad)
            if valid[env[:, None], endpoints[env, slot]].all(axis=1).any():
                raise ValueError('active rest lengths and compliance must be finite and nonnegative')
    if previous is not None:
        ids, pairs, values = previous
        if (ids.ndim != 2 or len(ids) != nenv or pairs.shape != ids.shape + (2,) or pairs.dtype.kind not in 'iu'
                or values.shape != ids.shape or values.dtype != np.float32):
            raise ValueError('incompatible edge history')
        _check_ids(ids, ids != -1)
    capacity = max(1, edge_id.shape[1], 0 if previous is None else previous[0].shape[1])
    model = Model(particles, capacity, iterations, float(np.float32(timestep)))
    data = SimpleNamespace(nenv=nenv, position=position, velocity=velocity, acceleration=acceleration,
                           inv_mass=inv_mass, valid=valid, capacity=edge_id.shape[1])
    for name, array in [('keys', _keys(edge_id, endpoints)), ('constraint_valid', constraint_valid),
                        ('rest_length', rest_length), ('compliance', compliance)]:
        padded = np.zeros((nenv, capacity, *array.shape[2:]), np.float32)
        padded[:, :array.shape[1]] = array
        setattr(data, name, padded)
    data.old_keys = np.full((nenv, capacity, 5), -1, np.float32)
    data.old_multiplier = np.zeros((nenv, capacity), np.float32)
    if previous is not None:
        ids, pairs, values = previous
        data.old_keys[:, :ids.shape[1]] = _keys(ids, pairs)
        data.old_multiplier[:, :ids.shape[1]] = values
    return model, data


def unpack(batches, nenv, capacity):
    count, source, offsets, incident, migrated, keys, multiplier, predicted, points, speed = (
        np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv] for parts in zip(*batches, strict=True))
    keys = keys[:, :capacity].astype(np.int64)
    ids = keys[..., 0] | (keys[..., 1] << 21) | (keys[..., 2] << 42)
    history = EdgeHistory(ids, keys[..., 3:], multiplier[:, :capacity, 0])
    return DynamicTopologyStep(count[:, 0, 0].astype(np.int64), source[:, :capacity, 0].astype(np.int64),
                               offsets[..., 0].astype(np.int64), incident[:, :2 * capacity, 0].astype(np.int64),
                               migrated[:, :capacity, 0], history, predicted, points, speed)


def pbd_dynamic_topology(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    kernel = build(model)
    return unpack([kernel.simulate_batch(*batch) for batch in kernel.batches(data)], data.nenv, data.capacity)
