"""Resident XPBD step for prescribed paths on a deforming triangle mesh."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.solver.linesearch.solver_linesearch.kernel import _Arena, _not, _Tile, execute_ops
from neuron_sim.pbd.boundary.pbd_surface_slider.kernel import _dot, _gather, _inverse
from neuron_sim.types import Binding


class MaterialAnchorPath(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    face: np.ndarray
    weights: np.ndarray
    anchor: np.ndarray
    anchor_velocity: np.ndarray
    multiplier: np.ndarray
    node_force: np.ndarray
    work: np.ndarray
    no_response: np.ndarray


BINDING = Binding('pbd_material_anchor_path',
                  ('timestep', 'initial_position', 'initial_velocity', 'acceleration', 'inv_mass', 'key_time',
                   'key_weights', 'time', 'rate', 'target', 'target_velocity', 'compliance', 'valid',
                   'constraint_valid'), MaterialAnchorPath._fields)


class Model(NamedTuple):
    particles: int
    triangles: np.ndarray
    faces: np.ndarray
    iterations: int


def _sum3(value):
    return value.part(0, 1) + value.part(1, 1) + value.part(2, 1)


def _select(options, masks):
    result = options[0]
    for mask, option in zip(masks[1:], options[1:], strict=True):
        result = mask.where(option, result)
    return result


def _vertices(field, route, masks):
    return _select([_gather(field, triangle) for triangle in route], masks)


def _scatter(field, route, masks, change, moving):
    cx = field.arena.cx
    for triangle, mask in zip(route, masks, strict=True):
        updated = _gather(field, triangle) + change
        write = (mask * moving).expand(3, 3)
        for corner, node in enumerate(triangle):
            cx.issue('copy_if', field.tile.rows(int(node), 1), updated.tile.rows(corner, 1), write.tile.rows(corner, 1))


def _sample(fields, row, faces, route, valid, mass, inv_square):
    arena = mass.arena
    mark = len(arena.temps)
    spans = len(faces)
    enabled = fields['constraint_valid'].part(row, 1).op('copy')
    clock, rate = (enabled.where(fields[name].part(row, 1), 0.) for name in ('time', 'rate'))
    keys = enabled.where(fields['key_time'].part(row * (spans + 1), spans + 1), 0.)
    passed = rate.op('lt', 0.).where(clock > keys, _not(keys > clock))
    moving = passed.part(0, 1) * _not(passed.part(spans, 1))
    bounds = [enabled.op('fill', 1.), *(passed.part(index, 1) for index in range(1, spans)), enabled.op('fill', 0.)]
    masks = [bounds[index] - bounds[index + 1] for index in range(spans)]
    present = _vertices(valid, route, masks)
    active = enabled * present.part(0, 1) * present.part(1, 1) * present.part(2, 1)
    face = _select([clock.op('fill', float(index)) for index in faces], masks)
    arena.cx.issue('copy', fields['face'].tile.rows(row, 1), active.where(face, -1.).tile)
    start, end = (_select([keys.part(index + offset, 1) for index in range(spans)], masks) for offset in (0, 1))
    inverse = _inverse(active.where(end - start, 1.))
    fraction = (clock - start) * inverse
    fraction = fraction.op('lt', 0.).where(fraction.op('fill', 0.), fraction)
    fraction = (end > clock).where(fraction, 1.)
    endpoints = fields['key_weights'].part(row * spans * 6, spans * 6)
    pair = active.where(_select([endpoints.part(index * 6, 6) for index in range(spans)], masks), 0.)
    left, right = pair.part(0, 3), pair.part(3, 3)
    weights = (fraction.op('fill', 1.) - fraction) * left + fraction * right
    slope = (right - left) * (moving.where(rate, 0.) * inverse)
    for corner in range(3):
        arena.cx.issue('copy', fields['weights'].tile.rows(row, 1).cols(corner), weights.tile.rows(corner, 1))
    mobility = weights * _vertices(mass, route, masks)
    response = _sum3(mobility * weights)
    silent = response.op('le', 0.)
    arena.cx.issue('copy', fields['no_response'].tile.rows(row, 1), silent.tile)
    solve = _not(silent)
    alpha = solve.where(fields['compliance'].part(row, 1), 0.) * inv_square
    gain = _inverse(solve.where(response + alpha, 1.))
    arena.trim(mark, (*masks, weights, slope, mobility, solve, alpha, gain))
    return masks, weights, slope, mobility, solve, alpha, gain


def emit(cx, model, constants=()):
    arena = _Arena(cx)
    fields = {name: _Tile(arena, tile) for name, tile in cx.fields.items()}
    step = fields['timestep']
    inv_square = _inverse(step * step)
    valid = fields['valid'].op('copy')
    mass = valid.where(fields['inv_mass'], 0.)
    dynamic = _not(mass.op('le', 0.))
    original, state = fields['initial_position'], fields['position']
    free = original + step * (fields['initial_velocity'] + step * fields['acceleration'])
    predicted = valid.where(dynamic.where(free, original), 0.)
    cx.issue('copy', fields['predicted_position'].tile, predicted.tile)
    cx.issue('copy', state.tile, predicted.tile)
    for name in ('multiplier', 'node_force'):
        cx.issue('fill', fields[name].tile, fields[name].tile, 0.)
    routes = model.triangles[model.faces]
    samples = [_sample(fields, row, model.faces[row], route, valid, mass, inv_square)
               for row, route in enumerate(routes)]
    mark = len(arena.temps)
    for _ in range(model.iterations):
        for row, route in enumerate(routes):
            masks, weights, _, mobility, solve, alpha, gain = samples[row]
            current = _sum3(weights * _vertices(state, route, masks))
            multiplier = fields['multiplier'].part(row, 1)
            residual = solve.where(fields['target'].part(row, 1), 0.) - current - alpha * multiplier
            change = solve.where(residual * gain, 0.)
            cx.issue('add', multiplier.tile, multiplier.tile, change.tile)
            _scatter(state, route, masks, mobility * change, solve * _not(mobility.op('le', 0.)))
            arena.trim(mark)
    speed = dynamic.where((state - original) * _inverse(step), 0.)
    cx.issue('copy', fields['velocity'].tile, speed.tile)
    mark = len(arena.temps)
    for row, route in enumerate(routes):
        masks, weights, slope, _, solve, _, _ = samples[row]
        vertices = _vertices(state, route, masks)
        anchor = _sum3(weights * vertices)
        migration = _sum3(slope * vertices)
        velocity = _sum3(weights * _vertices(speed, route, masks)) + migration
        force = fields['multiplier'].part(row, 1) * inv_square
        _scatter(fields['node_force'], route, masks, weights * force, solve)
        relative = solve.where(fields['target_velocity'].part(row, 1), 0.) - migration
        work = solve.where(step * _dot(force, relative), 0.)
        for name, value in (('anchor', anchor), ('anchor_velocity', velocity), ('work', work)):
            cx.issue('copy', fields[name].tile.rows(row, 1), value.tile)
        arena.trim(mark)
    arena.trim(0)


def build(model, G=1):
    cx = conv.Context(G)
    count, spans = model.faces.shape
    particles = model.particles
    vector = (particles, 3)
    scalar = (particles, 1)
    row = (count, 1)
    xyz = (count, 3)
    sizes = ((1, 1), vector, vector, vector, scalar, (count * (spans + 1), 1), (count * spans * 6, 1),
             row, row, xyz, xyz, row, scalar, row, vector, vector, vector, row, xyz, xyz, xyz, xyz, vector, row, row)
    integers = {'valid', 'constraint_valid', 'face', 'no_response'}
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in integers else nl.float32)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def path(dt, position, velocity, acceleration, mass, keys, endpoints, clock, rate, target, speed, soft,
             valid, enabled):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((dt, position, velocity, acceleration, mass, keys, endpoints, clock, rate,
                                       target, speed, soft, valid, enabled)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       path, shapes[:len(inputs)], inputs)


def prepare(timestep, position, velocity, acceleration, inv_mass, triangles, faces, key_time, key_weights, time, rate,
            target, target_velocity, compliance, valid, constraint_valid, iterations):
    """Pack dynamic fields without evaluating the path clock or choosing a triangle."""
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected positive finite timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    envs, particles, axes = position.shape
    count, spans = faces.shape
    shape = envs, count
    if (axes != 3 or velocity.shape != position.shape or acceleration.shape != position.shape
            or inv_mass.shape != (envs, particles) or valid.shape != inv_mass.shape or not spans
            or key_time.shape != (*shape, spans + 1) or key_weights.shape != (*shape, spans, 2, 3)
            or target.shape != (*shape, 3) or target_velocity.shape != target.shape
            or any(array.shape != shape for array in (time, rate, compliance, constraint_valid))):
        raise ValueError('inconsistent path or particle dimensions')
    floats = (position, velocity, acceleration, inv_mass, key_time, key_weights, time, rate, target, target_velocity,
              compliance)
    if valid.dtype != bool or constraint_valid.dtype != bool or any(array.dtype != np.float32 for array in floats):
        raise TypeError('expected float32 data and boolean masks')
    if not np.isfinite(inv_mass[valid]).all() or (inv_mass[valid] < 0).any():
        raise ValueError('invalid inverse mass')
    for table, limit in ((triangles, particles), (faces, len(triangles))):
        if table.ndim != 2 or table.dtype.kind not in 'iu' or (table < 0).any() or (table >= limit).any():
            raise ValueError('invalid topology')
    if triangles.shape[1] != 3:
        raise ValueError('expected triangular faces')
    keys, bary = key_time[constraint_valid], key_weights[constraint_valid]
    if (not np.isfinite(keys).all() or (keys[:, 1:] <= keys[:, :-1]).any()
            or not all(np.isfinite(field[constraint_valid]).all() for field in (time, rate))):
        raise ValueError('invalid path clock')
    tolerance = 3 * np.finfo(np.float32).eps
    if (not np.isfinite(bary).all() or (bary < 0).any() or (bary > 1).any()
            or (abs(bary.sum(axis=-1) - 1) > tolerance).any()):
        raise ValueError('invalid barycentric endpoints')
    nodes = triangles[faces[np.nonzero(constraint_valid)[1]]]
    shared = nodes[:, :-1, :, None] == nodes[:, 1:, None, :]
    incoming = bary[:, :-1, 1]
    repeated = any((nodes[..., corner] == nodes[..., corner - 1]).any() for corner in range(3))
    if (repeated or (shared.sum(axis=(-1, -2)) < 2).any()
            or (incoming[~shared.any(axis=-1)] != 0).any()
            or (abs((incoming[..., None] * shared).sum(axis=-2) - bary[:, 1:, 0]) > tolerance).any()):
        raise ValueError('expected distinct vertices and continuous paths')
    if not particles:
        particles = 1
        position = velocity = acceleration = np.zeros((envs, 1, 3), np.float32)
        inv_mass = np.zeros((envs, 1), np.float32)
        valid = np.zeros((envs, 1), bool)
    if not count:
        triangles = np.zeros((1, 3), np.int32)
        faces = np.zeros((1, 1), np.int32)
        time = rate = compliance = np.zeros((envs, 1), np.float32)
        target = target_velocity = np.zeros((envs, 1, 3), np.float32)
        key_time = np.zeros((envs, 1, 2), np.float32)
        key_weights = np.zeros((envs, 1, 1, 2, 3), np.float32)
        constraint_valid = np.zeros((envs, 1), bool)
    data = SimpleNamespace(nenv=envs, timestep=np.full(envs, step, np.float32), initial_position=position,
                           initial_velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, key_time=key_time,
                           key_weights=key_weights, time=time, rate=rate, target=target,
                           target_velocity=target_velocity, compliance=compliance, valid=valid,
                           constraint_valid=constraint_valid)
    return Model(particles, triangles, faces, int(iterations)), data


def unpack(batches, envs, particles, count):
    result = []
    for index, name in enumerate(BINDING.writes):
        size = particles if name in ('predicted_position', 'position', 'velocity', 'node_force') else count
        dtype = {'face': np.dtype('intp'), 'no_response': bool}.get(name, np.float32)
        shape = (envs, size) if name in ('face', 'work', 'no_response') else (envs, size, 3)
        if batches:
            array = np.concatenate([batch[index] for batch in batches]).reshape(-1, *batches[0][index].shape[2:])
            result.append(array[:envs, :size].reshape(shape).astype(dtype, copy=False))
        else:
            result.append(np.empty(shape, dtype))
    return MaterialAnchorPath(*result)


def pbd_material_anchor_path(timestep, position, velocity, acceleration, inv_mass, triangles, faces, key_time,
                             key_weights, time, rate, target, target_velocity, compliance, valid, constraint_valid,
                             iterations):
    model, data = prepare(timestep, position, velocity, acceleration, inv_mass, triangles, faces, key_time, key_weights,
                          time, rate, target, target_velocity, compliance, valid, constraint_valid, iterations)
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    result = unpack(batches, data.nenv, position.shape[1], len(faces))
    active = result.face >= 0
    if (compliance[active] < 0).any() or not all(np.isfinite(field[active]).all()
                                                for field in (target, target_velocity, compliance)):
        raise ValueError('expected finite target motion and nonnegative finite compliance')
    return result
