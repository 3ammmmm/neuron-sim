"""Normal smoothing and signed-volume recovery on resident disjoint shells."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3, emit_scale_add
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('pbd_volume_smoothing',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'rest_volume',
                   'compliance', 'valid', 'face_valid'),
                  ('predicted_position', 'position', 'velocity', 'volume', 'correction'))
VolumeSmoothingStep = namedtuple('VolumeSmoothingStep', BINDING.writes)
Model = namedtuple('Model', 'particles components triangles face_component iterations')


def _zeros(cx, rows, width=1):
    value = cx.temp(rows, width)
    cx.issue('fill', value, value, 0.)
    return value


def _masked(cx, vector, mask):
    result = _zeros(cx, *vector.shape)
    for axis in range(vector.shape[1]):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _scale(cx, vector, factor):
    for axis in range(3):
        column = vector.cols(axis)
        cx.issue('mul', column, column, factor)


def _predict(cx):
    fields = cx.fields
    mass = fields['inv_mass']
    zero = _zeros(cx, *mass.shape)
    positive = cx.binary('greater', mass, zero)
    dynamic = cx.select(fields['valid'], positive, 0.)
    predicted = _masked(cx, fields['position'], fields['valid'])
    speed = cx.binary('mul_rows', fields['acceleration'], fields['timestep'])
    cx.issue('add', speed, speed, fields['velocity'])
    cx.issue('mul_rows', speed, speed, fields['timestep'])
    cx.issue('add', speed, speed, predicted)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), speed.cols(axis), dynamic)
    for tile in (zero, positive, dynamic, speed):
        cx.release(tile)
    fields['predicted_position'] = predicted
    return cx.binary('copy', predicted)


def _areas(cx, points, faces):
    first, second, third = [conv.gather_static(cx, points, column) for column in faces.T]
    cx.issue('sub', second, second, first)
    cx.issue('sub', third, third, first)
    area = emit_cross(cx, second, third)
    cx.release(second)
    cx.release(third)
    return first, area


def _topology(cx, points, faces, components, valid, count):
    first, area = _areas(cx, points, faces)
    cx.release(first)
    magnitude = cx.binary('abs', area)
    cx.release(area)
    total = cx.temp(len(faces), 1)
    cx.issue('sum_cols', total, magnitude)
    cx.release(magnitude)
    zero = _zeros(cx, len(faces))
    nonzero = cx.binary('greater', total, zero)
    enabled = cx.select(cx.fields['face_valid'], nonzero, 0.)
    for tile in (nonzero, total, zero):
        cx.release(tile)
    for column in faces.T:
        mask = conv.gather_static(cx, valid, column)
        cx.issue('mul', enabled, enabled, mask)
        cx.release(mask)

    source = faces.ravel()
    neighbor = np.roll(faces, -1, axis=1).ravel()
    edges = np.stack((source, neighbor), axis=1)
    unique, indices = np.unique(np.concatenate((edges, edges[:, ::-1])), axis=0, return_inverse=True)
    forward, reverse = np.split(indices.ravel(), 2)
    counts = _zeros(cx, len(unique))
    for corner in range(3):
        conv.scatter_add_static(cx, counts, forward[corner::3], enabled)
    paired = cx.binary('fill', enabled, 1.)
    for corner in range(3):
        for direction in (forward, reverse):
            hits = conv.gather_static(cx, counts, direction[corner::3])
            cx.issue('offset', hits, hits, -1.)
            cx.issue('abs', hits, hits)
            cx.issue('le', hits, hits, 0.)
            cx.issue('mul', paired, paired, hits)
            cx.release(hits)
    cx.release(counts)
    cx.issue('offset', paired, paired, -1.)
    cx.issue('mul', paired, paired, enabled)
    faults = _zeros(cx, count)
    conv.scatter_add_static(cx, faults, components, paired)
    cx.release(paired)
    cx.issue('ge', faults, faults, 0.)
    closed = conv.gather_static(cx, faults, components)
    cx.release(faults)
    cx.issue('mul', enabled, enabled, closed)
    cx.release(closed)
    degree = _zeros(cx, points.shape[0])
    for column in faces.T:
        conv.scatter_add_static(cx, degree, column, enabled)
    active = cx.binary('ge', degree, 1.)
    return enabled, active, degree, source, neighbor


def _geometry(cx, points, faces, components, owners, enabled, active, volume, gradient):
    first, area = _areas(cx, points, faces)
    normal = _masked(cx, area, enabled)
    cx.release(area)
    cx.issue('fill', gradient, gradient, 0.)
    for column in faces.T:
        conv.scatter_add_static(cx, gradient, column, normal)
    cx.issue('scale', gradient, gradient, 1 / 6)
    origins = _zeros(cx, volume.shape[0], 3)
    for index in reversed(range(len(owners))):
        origin = origins.rows(int(owners[index]), 1)
        for axis in range(3):
            cx.issue('copy_if', origin.cols(axis), points.rows(index, 1).cols(axis), active.rows(index, 1))
    base = conv.gather_static(cx, origins, components)
    cx.release(origins)
    cx.issue('sub', first, first, base)
    cx.release(base)
    terms = emit_dot3(cx, first, normal)
    cx.release(first)
    cx.release(normal)
    cx.issue('fill', volume, volume, 0.)
    conv.scatter_add_static(cx, volume, components, terms)
    cx.release(terms)
    cx.issue('scale', volume, volume, 1 / 6)


def _commit(cx, points, direction, scale):
    update = emit_scale_add(cx, points, scale, direction)
    magnitude = cx.binary('abs', scale)
    zero = _zeros(cx, *scale.shape)
    changed = cx.binary('greater', magnitude, zero)
    for axis in range(3):
        cx.issue('copy_if', points.cols(axis), update.cols(axis), changed)
    for tile in (magnitude, zero, changed, update):
        cx.release(tile)


def _smooth(cx, points, ring, gradient, mass, alpha, multiplier):
    enabled, inverse, source, neighbor = ring
    offsets = conv.gather_static(cx, points, neighbor)
    center = conv.gather_static(cx, points, source)
    cx.issue('sub', offsets, offsets, center)
    cx.release(center)
    edge_mask = conv.gather_static(cx, enabled, np.repeat(np.arange(len(source) // 3), 3))
    _scale(cx, offsets, edge_mask)
    cx.release(edge_mask)
    mean = _zeros(cx, *points.shape)
    conv.scatter_add_static(cx, mean, source, offsets)
    cx.release(offsets)
    _scale(cx, mean, inverse)
    squared = emit_dot3(cx, gradient, gradient)
    zero = _zeros(cx, *mass.shape)
    live = cx.binary('greater', squared, zero)
    safe = cx.select(live, squared, 1.)
    factor = emit_rsqrt(cx, safe)
    _scale(cx, gradient, factor)
    curvature = emit_dot3(cx, mean, gradient)
    cx.issue('scale', curvature, curvature, .25)
    history = cx.binary('mul', alpha, multiplier)
    cx.issue('sub', curvature, curvature, history)
    movable = cx.binary('greater', mass, zero)
    cx.issue('mul', live, live, movable)
    denominator = cx.binary('add', mass, alpha)
    response = emit_recip_or(cx, denominator, live, 0.)
    cx.issue('mul', curvature, curvature, response)
    cx.issue('add', multiplier, multiplier, curvature)
    cx.issue('mul', curvature, curvature, mass)
    _commit(cx, points, gradient, curvature)
    for tile in (mean, squared, zero, live, safe, factor, curvature, history, movable, denominator, response):
        cx.release(tile)


def _restore(cx, points, gradient, owners, mass, volume, correction):
    terms = emit_dot3(cx, gradient, gradient)
    cx.issue('mul', terms, terms, mass)
    response = _zeros(cx, *volume.shape)
    conv.scatter_add_static(cx, response, owners, terms)
    zero = _zeros(cx, *volume.shape)
    live = cx.binary('greater', response, zero)
    inverse = emit_recip_or(cx, response, live, 0.)
    residual = cx.binary('sub', cx.fields['rest_volume'], volume)
    delta = cx.select(live, residual, 0.)
    cx.issue('mul', delta, delta, inverse)
    cx.issue('add', correction, correction, delta)
    scale = conv.gather_static(cx, delta, owners)
    cx.issue('mul', scale, scale, mass)
    _commit(cx, points, gradient, scale)
    for tile in (terms, response, zero, live, inverse, residual, delta, scale):
        cx.release(tile)


def emit(cx, model, constants):
    particles, count, triangles, components, rounds = model
    fields = cx.fields
    projected = _predict(cx)
    pairs = np.stack((np.repeat(components, 3), triangles.ravel()), axis=1)
    keys, local = np.unique(pairs, axis=0, return_inverse=True)
    owners, nodes = keys.T
    faces = local.reshape(-1, 3)
    points = conv.gather_static(cx, projected, nodes)
    valid = conv.gather_static(cx, fields['valid'], nodes)
    enabled, active, degree, source, neighbor = _topology(cx, points, faces, components, valid, count)
    cx.release(valid)
    safe_points = _masked(cx, points, active)
    cx.release(points)
    points = safe_points
    if rounds:
        ring = enabled, emit_recip_or(cx, degree, active, 0.), source, neighbor
        raw_mass = conv.gather_static(cx, fields['inv_mass'], nodes)
        mass = cx.select(active, raw_mass, 0.)
        cx.release(raw_mass)
        raw_alpha = conv.gather_static(cx, fields['compliance'], owners)
        alpha = cx.select(active, raw_alpha, 0.)
        cx.release(raw_alpha)
        step = fields['timestep'].cols(0)
        squared = cx.binary('mul', step, step)
        inverse = emit_recip(cx, squared)
        cx.issue('mul_rows', alpha, alpha, inverse)
        cx.release(squared)
        cx.release(inverse)
        multiplier = _zeros(cx, len(nodes))
    cx.release(degree)
    correction = fields['correction'] = _zeros(cx, count)
    volume = fields['volume'] = cx.temp(count, 1)
    gradient = cx.temp(len(nodes), 3)
    geometry = (cx, points, faces, components, owners, enabled, active, volume, gradient)
    _geometry(*geometry)
    begin = len(cx.ops)
    if rounds:
        _smooth(cx, points, ring, gradient, mass, alpha, multiplier)
        _geometry(*geometry)
    inner = len(cx.ops)
    if rounds:
        _restore(cx, points, gradient, owners, mass, volume, correction)
        _geometry(*geometry)
    end = len(cx.ops)
    for index, node in enumerate(nodes):
        for axis in range(3):
            cx.issue('copy_if', projected.rows(int(node), 1).cols(axis), points.rows(index, 1).cols(axis),
                     active.rows(index, 1))
    fields['original_position'] = fields['position']
    fields['position'] = fields['projected_position'] = projected
    fields['velocity'] = cx.temp(particles, 3)
    pbd_velocity_recovery.emit(cx, particles, ())
    return begin, inner, end


def build(m, G=1):
    particles, count, triangles, _, rounds = m
    cx = conv.Context(G)
    sizes = [(1, 3)] + [(particles, 3)] * 3 + [(particles, 1), (count, 1), (count, 1), (particles, 1),
                                                (len(triangles), 1)]
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name.endswith('valid') else nl.float32)
    begin, inner, end = emit(cx, m, ())
    setup, smooth = tuple(cx.ops[:begin]), tuple(cx.ops[begin:inner])
    restore, finish = tuple(cx.ops[inner:end]), tuple(cx.ops[end:])
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(timestep, position, velocity, acceleration, inv_mass, rest_volume, compliance, valid, face_valid):
        args = (timestep, position, velocity, acceleration, inv_mass, rest_volume, compliance, valid, face_valid)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, setup)

        def newton(index):
            conv.execute_ops(slots, restore)

        def iteration(index):
            conv.execute_ops(slots, smooth)
            nl.fori_loop(0, 6, newton, unroll=False)

        if rounds:
            nl.fori_loop(0, rounds, iteration, unroll=False)
        conv.execute_ops(slots, finish)
        result = []
        for slot in outputs:
            output = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[slot])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(sizes)], (np.float32,) * 7 + (np.int32,) * 2)


def prepare(timestep, position, velocity, acceleration, inv_mass, rest_volume, compliance,
            triangles, face_component, valid, face_valid, iterations):
    data = SimpleNamespace(**locals())
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    step = np.asarray(timestep, np.float32)
    if step.ndim or not 0 < step < np.inf:
        raise ValueError('expected positive finite timestep')
    envs, particles, width = position.shape
    count = rest_volume.shape[1]
    if (width != 3 or velocity.shape != position.shape or acceleration.shape != position.shape
            or inv_mass.shape != (envs, particles) or valid.shape != inv_mass.shape
            or rest_volume.shape != (envs, count) or compliance.shape != rest_volume.shape
            or face_valid.shape != (envs, len(triangles))):
        raise ValueError('inconsistent frame dimensions')
    if (valid.dtype != bool or face_valid.dtype != bool
            or any(getattr(data, name).dtype != np.float32 for name in BINDING.reads[1:7])):
        raise TypeError('expected float32 data and boolean masks')
    if (triangles.shape != (len(triangles), 3) or face_component.shape != (len(triangles),)
            or triangles.dtype.kind not in 'iu' or face_component.dtype.kind not in 'iu'
            or np.any(triangles < 0) or np.any(triangles >= particles)
            or np.any(face_component < 0) or np.any(face_component >= count)):
        raise ValueError('expected in-range triangle and component indices')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('expected nonnegative inverse mass')
    data.nenv = envs
    data.ncomponent = count
    data.timestep = np.broadcast_to(step, (envs, 3))
    if not len(triangles):
        triangles = np.zeros((1, 3), int)
        face_component = np.zeros(1, int)
        data.face_valid = np.zeros((envs, 1), bool)
        if not count:
            data.rest_volume = data.compliance = np.zeros((envs, 1), np.float32)
    return Model(particles, max(count, 1), triangles.astype(int), face_component.astype(int), int(iterations)), data


def pbd_volume_smoothing(*args, **kwargs):
    model, data = prepare(*args, **kwargs)
    count = data.ncomponent
    if not data.nenv or not model.particles:
        empty = np.zeros((data.nenv, count), np.float32)
        return VolumeSmoothingStep(data.position.copy(), data.position.copy(), data.velocity.copy(),
                                   empty, empty.copy())
    kernel = build(model)
    batches = [kernel.simulate_batch(*batch) for batch in kernel.batches(data)]
    arrays = [np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)]
    return VolumeSmoothingStep(*arrays[:3], *(array[:, :count, 0] for array in arrays[3:]))
