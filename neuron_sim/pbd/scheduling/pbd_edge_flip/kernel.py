"""Runtime oriented surface edits and a resident compliant distance sweep."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.scheduling.pbd_dynamic_topology import kernel as topology
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.pbd.scheduling.pbd_dynamic_topology.kernel import _equal, _put, _scratch
from neuron_sim.types import Binding

BINDING = Binding('pbd_edge_flip',
                  ('position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'material', 'compliance',
                   'triangles', 'requests', 'face_valid', 'old_keys', 'old_multiplier'),
                  ('new_triangles', 'accepted', 'face_edges', 'neighbors', 'rest_length', *topology.BINDING.writes))


class Model(NamedTuple):
    particles: int
    faces: int
    requests: int
    capacity: int
    timestep: float


class EdgeFlipStep(NamedTuple):
    triangles: np.ndarray
    accepted: np.ndarray
    face_edges: np.ndarray
    neighbors: np.ndarray
    rest_length: np.ndarray
    step: topology.DynamicTopologyStep


def _same(cx, left, right):
    diff = cx.binary('sub', left, right)
    cx.issue('abs', diff, diff)
    cx.issue('lt', diff, diff, .5)
    return diff


def _ordered(cx, left, right):
    reverse = cx.binary('greater', left, right)
    return cx.select(reverse, right, left), cx.select(reverse, left, right)


def _gather(cx, table, index):
    result = cx.temp(1, table.shape[1])
    cx.issue('fill', result, result, 0.)
    for node in range(table.shape[0]):
        mask = _equal(cx, index, node)
        _put(cx, result, table.rows(node, 1), mask)
        cx.release(mask)
    return result


def _sides(faces):
    for face in range(faces.shape[0]):
        row = faces.rows(face, 1)
        for side in range(3):
            yield face, side, row.cols(side), row.cols((side + 1) % 3), row.cols((side + 2) % 3)


def _orientation(cx, accept, table, indices):
    with _scratch(cx):
        start, end, tip, other = [_gather(cx, table, index) for index in indices]
        patch = ((start, end, tip), (end, start, other), (tip, other, end), (other, tip, start))
        normals = [emit_cross(cx, cx.binary('sub', second, first), cx.binary('sub', third, first))
                   for first, second, third in patch]
        direction = cx.binary('add', normals[0], normals[1])
        zero = cx.binary('fill', accept, 0.)
        for normal in normals:
            positive = cx.binary('greater', emit_dot3(cx, normal, direction), zero)
            cx.issue('mul', accept, accept, positive)


def _request(cx, model, slot, enabled, locked, occupied, active):
    fields = cx.fields
    pair = fields['requests'].rows(slot, 1)
    start, end = _ordered(cx, pair.cols(0), pair.cols(1))
    accept = fields['accepted'].rows(slot, 1)
    cx.issue('greater', accept, end, start)
    tips = [cx.binary('fill', start, -1.) for _ in range(2)]
    counts = [cx.binary('fill', start, 0.) for _ in range(2)]
    hits = []
    for face, _, first, second, opposite in _sides(fields['triangles']):
        for index, (left, right) in enumerate(((start, end), (end, start))):
            hit = cx.binary('mul', _same(cx, first, left), _same(cx, second, right))
            cx.issue('mul', hit, hit, enabled[face])
            cx.issue('add', counts[index], counts[index], hit)
            cx.issue('copy_if', tips[index], opposite, hit)
            busy = cx.binary('mul', locked[face], hit)
            cx.issue('mul', accept, accept, cx.binary('lt', busy, .5))
            hits.append((face, index, hit))
    for count in counts:
        cx.issue('mul', accept, accept, _equal(cx, count, 1))
    low, high = _ordered(cx, *tips)
    cx.issue('mul', accept, accept, cx.binary('greater', high, low))
    diagonal = cx.binary('add', cx.binary('scale', low, float(model.particles)), high)
    for identity in occupied:
        cx.issue('mul', accept, accept, cx.binary('lt', _same(cx, identity, diagonal), .5))
    for table in ('position', 'material'):
        _orientation(cx, accept, fields[table], (start, end, *tips))
    cx.issue('add', active, active, accept)
    for face, index, hit in hits:
        cx.issue('mul', hit, hit, accept)
        cx.issue('add', locked[face], locked[face], hit)
        row = fields['new_triangles'].rows(face, 1)
        for col, value in enumerate((tips[index], tips[1 - index], (end, start)[index])):
            cx.issue('copy_if', row.cols(col), value, hit)
    return cx.select(accept, diagonal, -1.)


def _rebuild(cx, model, enabled):
    fields = cx.fields
    sides = list(_sides(fields['new_triangles']))
    sentinel = float(model.particles ** 2)
    pending = cx.temp(1, len(sides))
    pairs = []
    for index, (face, _, first, second, _) in enumerate(sides):
        low, high = _ordered(cx, first, second)
        pairs.append((low, high))
        identity = cx.binary('add', cx.binary('scale', low, float(model.particles)), high)
        cx.issue('copy', pending.cols(index), cx.select(enabled[face], identity, sentinel))
    for name, value in (('face_edges', -1.), ('neighbors', -1.), ('keys', -1.),
                        ('constraint_valid', 0.), ('rest_length', 0.)):
        cx.issue('fill', fields[name], fields[name], value)
    for edge in range(len(sides)):
        with _scratch(cx):
            key = fields['keys'].rows(edge, 1)
            identity = key.cols(0)
            cx.issue('min_cols', identity, pending)
            valid = fields['constraint_valid'].rows(edge, 1)
            cx.issue('lt', valid, identity, sentinel)
            cx.issue('fill', key.cols(1, 2), key.cols(1, 2), 0.)
            count, total, rank, removed = [cx.binary('fill', valid, value)
                                           for value in (0., 0., float(edge), sentinel)]
            hits = []
            for index, (face, side, *_) in enumerate(sides):
                hit = _same(cx, pending.cols(index), identity)
                cx.issue('mul', hit, hit, valid)
                hits.append(hit)
                cx.issue('add', count, count, hit)
                cx.issue('add', total, total, cx.binary('scale', hit, float(face)))
                cx.issue('copy_if', pending.cols(index), removed, hit)
                cx.issue('copy_if', fields['face_edges'].rows(face, 1).cols(side), rank, hit)
                for col, value in enumerate(pairs[index], 3):
                    cx.issue('copy_if', key.cols(col), value, hit)
            two = _equal(cx, count, 2)
            boundary = cx.select(cx.binary('ge', count, 3.), cx.binary('fill', count, -2.), -1.)
            for hit, (face, side, *_) in zip(hits, sides, strict=True):
                neighbor = cx.select(two, cx.binary('offset', total, -float(face)), boundary)
                cx.issue('copy_if', fields['neighbors'].rows(face, 1).cols(side), neighbor, hit)
    points = []
    for col in (3, 4):
        coords = cx.temp(model.capacity, 3)
        cx.issue('fill', coords, coords, 0.)
        for node in range(model.particles):
            with _scratch(cx):
                mask = _equal(cx, fields['keys'].cols(col), node)
                values = cx.binary('mul_rows', cx.binary('fill', coords, 1.), fields['material'].rows(node, 1))
                _put(cx, coords, values, mask)
        points.append(coords)
    cx.issue('copy', fields['rest_length'], _normalize(cx, cx.binary('sub', *points)))


def _transition(cx, model):
    fields = cx.fields
    faces = fields['triangles']
    cx.issue('copy', fields['new_triangles'], faces)
    active = cx.temp(1, 1)
    cx.issue('fill', active, active, 0.)
    cx.issue('fill', fields['accepted'], fields['accepted'], 0.)
    fields['keys'] = cx.temp(model.capacity, 5)
    fields['constraint_valid'] = cx.temp(model.capacity, 1)
    old = fields['old_keys']
    fields['old_keys'] = cx.binary('copy', old)
    with _scratch(cx):
        enabled, locked, occupied = [], [], []
        for face in range(model.faces):
            keep = cx.binary('copy', fields['face_valid'].rows(face, 1))
            for col in range(3):
                cx.issue('mul', keep, keep, _gather(cx, fields['valid'], faces.rows(face, 1).cols(col)))
            enabled.append(keep)
            locked.append(cx.binary('fill', keep, 0.))
        for face, _, first, second, _ in _sides(faces):
            low, high = _ordered(cx, first, second)
            identity = cx.binary('add', cx.binary('scale', low, float(model.particles)), high)
            occupied.append(cx.select(enabled[face], identity, -1.))
        for slot in range(model.requests):
            added = cx.temp(1, 1)
            with _scratch(cx):
                cx.issue('copy', added, _request(cx, model, slot, enabled, locked, occupied, active))
                broadcast = cx.binary('mul_rows', cx.binary('fill', old.cols(0), 1.), added)
                match = _same(cx, old.cols(0), broadcast)
                cx.issue('copy_if', fields['old_keys'].cols(0), cx.binary('fill', match, -1.), match)
            occupied.append(added)
        _rebuild(cx, model, enabled)
    mass = fields['inv_mass']
    moving = cx.binary('mul_rows', cx.binary('fill', mass, 1.), cx.binary('ge', active, 1.))
    fields['inv_mass'] = cx.select(moving, mass, 0.)
    topology.emit(cx, topology.Model(model.particles, model.capacity, 1, model.timestep), ())
    idle = cx.binary('lt', moving, .5)
    for output, source in (('predicted_position', 'position'), ('projected_position', 'position'),
                           ('recovered_velocity', 'velocity')):
        _put(cx, fields[output], fields[source], idle)


def emit(cx, model, constants):
    original = cx.fields
    cx.fields = original.copy()
    with _scratch(cx):
        _transition(cx, model)
    cx.fields = original


def build(m, G=1):
    cx = conv.Context(G)
    vector, scalar = (m.particles, 3), (m.particles, 1)
    slot, key, face = (m.capacity, 1), (m.capacity, 5), (m.faces, 3)
    layout = (vector, vector, vector, scalar, scalar, vector, slot, face, (m.requests, 2), (m.faces, 1), key, slot,
              face, (m.requests, 1), face, face, slot, (1, 1), slot, (m.particles + 1, 1), (2 * m.capacity, 1),
              slot, key, slot, vector, vector, vector)
    for name, shape in zip((*BINDING.reads, *BINDING.writes), layout, strict=True):
        cx.fields[name] = cx.temp(*shape)
    emit(cx, m, ())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(layout)

    @nki.jit
    def frame(position, velocity, acceleration, inv_mass, valid, material, compliance, triangles, requests,
              face_valid, old_keys, old_multiplier):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((position, velocity, acceleration, inv_mass, valid, material, compliance,
                                       triangles, requests, face_valid, old_keys, old_multiplier)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot_index in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot_index])
        return (result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7],
                result[8], result[9], result[10], result[11], result[12], result[13], result[14])

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       frame, shapes[:len(BINDING.reads)])


def bind(timestep, position, velocity, acceleration, inv_mass, material, compliance, triangles, requests,
         valid, face_valid, previous=None):
    nenv, particles = valid.shape
    if particles <= 0 or particles ** 2 > 1 << 21:
        raise ValueError('expected positive node count with 21-bit edge keys')
    vectors = position, velocity, acceleration, material
    if any(array.dtype != np.float32 for array in (*vectors, inv_mass)):
        raise TypeError('PBD kernel requires float32 inputs')
    if (any(array.shape != (nenv, particles, 3) for array in vectors) or valid.dtype != np.bool_
            or inv_mass.shape != valid.shape or not (inv_mass[valid] >= 0).all()):
        raise ValueError('invalid particle vectors, validity or inverse masses')
    step = np.asarray(timestep, dtype=np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive scalar timestep')
    for array, width in ((triangles, 3), (requests, 2)):
        if array.ndim != 3 or array.shape[::2] != (nenv, width) or array.dtype.kind not in 'iu':
            raise ValueError('invalid batched index table')
    if face_valid.shape != triangles.shape[:2] or face_valid.dtype != np.bool_:
        raise ValueError('invalid face mask')
    nodes = triangles[face_valid]
    if (nodes < 0).any() or (nodes >= particles).any():
        raise ValueError('face index out of range')
    softness = np.asarray(compliance, dtype=np.float32)
    if softness.ndim or not np.isfinite(softness) or softness < 0:
        raise ValueError('invalid compliance')
    faces, slots = triangles.shape[1], requests.shape[1]
    capacity = 3 * max(faces, 1)
    if previous is not None:
        ids, pairs, values = previous
        if (ids.ndim != 2 or len(ids) != nenv or pairs.shape != ids.shape + (2,) or pairs.dtype.kind not in 'iu'
                or values.shape != ids.shape or values.dtype != np.float32):
            raise ValueError('incompatible edge history')
        topology._check_ids(ids, ids != -1)
        capacity = max(capacity, ids.shape[1])
    model = Model(particles, max(faces, 1), max(slots, 1), capacity, float(step))
    inputs = SimpleNamespace(nenv=nenv, faces=faces, slots=slots, material=material, valid=valid, inv_mass=inv_mass,
                             position=position, velocity=velocity, acceleration=acceleration,
                             compliance=np.full((nenv, capacity), softness, np.float32),
                             old_keys=np.full((nenv, capacity, 5), -1, np.float32),
                             old_multiplier=np.zeros((nenv, capacity), np.float32),
                             triangles=triangles if faces else np.zeros((nenv, 1, 3), np.int64),
                             requests=requests if slots else np.full((nenv, 1, 2), -1, np.int64),
                             face_valid=face_valid if faces else np.zeros((nenv, 1), bool))
    if previous is not None:
        inputs.old_keys[:, :ids.shape[1]] = topology._keys(ids, pairs)
        inputs.old_multiplier[:, :ids.shape[1]] = values
    return model, inputs


def unpack(batches, data):
    faces, accepted, edges, neighbors, rest = (
        np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:data.nenv]
        for parts in zip(*(batch[:5] for batch in batches), strict=True))
    step = topology.unpack([batch[5:] for batch in batches], data.nenv, 3 * data.faces)
    return EdgeFlipStep(faces[:, :data.faces].astype(data.triangles.dtype), accepted[:, :data.slots, 0].astype(bool),
                        edges[:, :data.faces].astype(np.int64), neighbors[:, :data.faces].astype(np.int64),
                        rest[:, :3 * data.faces, 0], step)


def pbd_edge_flip(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    kernel = build(model)
    return unpack([kernel.simulate_batch(*batch) for batch in kernel.batches(data)], data)
