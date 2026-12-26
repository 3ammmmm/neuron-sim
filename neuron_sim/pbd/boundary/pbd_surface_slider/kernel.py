"""Resident point-to-mesh XPBD with a masked frontier on the face axis."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch
from neuron_sim.primitives import prim_recip, prim_rsqrt
from neuron_sim.solver.linesearch.solver_linesearch.kernel import _Arena, _not, _Tile
from neuron_sim.types import Binding


class Model(NamedTuple):
    particles: int
    points: np.ndarray
    triangles: np.ndarray
    adjacency: np.ndarray
    iterations: int
    lock_edge: bool


class SurfaceSlider(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    face: np.ndarray
    weights: np.ndarray
    anchor: np.ndarray
    multiplier: np.ndarray
    boundary: np.ndarray
    no_response: np.ndarray


BINDING = Binding('pbd_surface_slider',
                  ('timestep', 'initial_position', 'initial_velocity', 'acceleration', 'inv_mass', 'initial_face',
                   'initial_weights', 'compliance', 'valid', 'constraint_valid'),
                  SurfaceSlider._fields)


def prepare(timestep, position, velocity, acceleration, inv_mass, points, triangles, adjacency, face, weights,
            compliance, valid, constraint_valid, iterations, lock_edge=True):
    """Separate static topology from batch inputs, without resolving any face on the host."""
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape):
        raise ValueError('expected matching particle vectors')
    envs, particles, _ = position.shape
    shape = (envs, len(points))
    if (inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape or face.shape != shape
            or weights.shape != (*shape, 3) or compliance.shape != shape or constraint_valid.shape != shape):
        raise ValueError('inconsistent particle or slider fields')
    if (any(field.dtype != np.float32 for field in (position, velocity, acceleration, inv_mass, weights, compliance))
            or valid.dtype != bool or constraint_valid.dtype != bool or face.dtype.kind not in 'iu'):
        raise TypeError('expected float32 data, integer faces and boolean masks')
    dt = np.asarray(timestep, np.float32)
    if (dt.ndim or not np.isfinite(dt) or dt <= 0 or (inv_mass[valid] < 0).any()
            or not np.isfinite(inv_mass[valid]).all()):
        raise ValueError('invalid timestep or inverse mass')
    model = Model(particles, points, triangles, adjacency, iterations, lock_edge)
    _validate(model)
    enabled = constraint_valid & valid[:, points]
    bary = weights[enabled]
    if ((face[enabled] < 0).any() or (face[enabled] >= len(triangles)).any() or not np.isfinite(bary).all()
            or (bary < 0).any() or (bary > 1).any() or (abs(bary.sum(axis=1) - 1) > 3 * np.finfo(np.float32).eps).any()
            or not np.isfinite(compliance[enabled]).all() or (compliance[enabled] < 0).any()):
        raise ValueError('invalid slider history or compliance')
    if not particles:
        position = velocity = acceleration = np.zeros((envs, 1, 3), np.float32)
        inv_mass = np.zeros((envs, 1), np.float32)
        valid = np.zeros((envs, 1), bool)
        model = model._replace(particles=1)
    if not len(points):
        model = model._replace(points=np.zeros(1, np.int32))
        face = np.zeros((envs, 1), np.int32)
        weights = np.zeros((envs, 1, 3), np.float32)
        compliance = np.zeros((envs, 1), np.float32)
        constraint_valid = np.zeros((envs, 1), bool)
    if not len(triangles):
        model = model._replace(triangles=np.zeros((1, 3), np.int32), adjacency=np.full((1, 3), -1, np.int32))
    return model, SimpleNamespace(nenv=envs, timestep=np.full(envs, dt, np.float32), initial_position=position,
                                  initial_velocity=velocity, acceleration=acceleration, inv_mass=inv_mass,
                                  initial_face=face, initial_weights=weights, compliance=compliance, valid=valid,
                                  constraint_valid=constraint_valid)


def _validate(model):
    particles, points, triangles, adjacency, iterations, lock = model
    if (not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0
            or not isinstance(lock, (bool, np.bool_))):
        raise ValueError('expected nonnegative iteration count and boolean lock')
    if (points.ndim != 1 or points.dtype.kind not in 'iu' or (points < 0).any() or (points >= particles).any()
            or triangles.ndim != 2 or triangles.shape[1] != 3 or adjacency.shape != triangles.shape
            or triangles.dtype.kind not in 'iu' or adjacency.dtype.kind != 'i' or (triangles < 0).any()
            or (triangles >= particles).any() or (adjacency < -1).any() or (adjacency >= len(triangles)).any()):
        raise ValueError('invalid slider topology')
    for source, slot in zip(*np.nonzero(adjacency >= 0), strict=True):
        dest = adjacency[source, slot]
        back = np.flatnonzero(adjacency[dest] == source)
        edge = {node for index, node in enumerate(triangles[source]) if index != slot}
        if (dest == source or len(back) != 1 or len(edge) != 2
                or edge != {node for index, node in enumerate(triangles[dest]) if index != back[0]}
                or triangles[source, slot] == triangles[dest, back[0]]):
            raise ValueError('expected reciprocal neighbors with matching edges')


def _dot(left, right):
    arena = left.arena
    return arena.own(_math.emit_dot3(arena.cx, left.tile, right.tile))


def _cross(left, right):
    arena = left.arena
    return arena.own(_math.emit_cross(arena.cx, left.tile, right.tile))


def _safe(value):
    return value.op('le', 0.).where(value.op('fill', 1.), value)


def _inverse(value):
    arena = value.arena
    return arena.own(prim_recip.emit_recip(arena.cx, value.tile, seed=lambda cx, arg: cx.binary('recip_exact', arg),
                                           steps=0))


def _gather(value, indices):
    return value.arena.own(conv.gather_static(value.arena.cx, value.tile, indices))


def _geometry(vertices, point):
    arena = point.arena
    first, second = vertices[1] - vertices[0], vertices[2] - vertices[0]
    area = _cross(first, second)
    squared = _dot(area, area)
    safe = _safe(squared)
    normal = area * arena.own(prim_rsqrt.emit_rsqrt(arena.cx, safe.tile))
    offset = point - vertices[0]
    inverse = _inverse(safe)
    second_weight = _dot(_cross(offset, second), area) * inverse
    third_weight = _dot(_cross(first, offset), area) * inverse
    target = arena.pack([-(second_weight + third_weight) + 1., second_weight, third_weight])
    fractions = []
    lengths = []
    for slot in range(3):
        left = vertices[(slot + 1) % 3]
        edge = vertices[(slot + 2) % 3] - left
        fractions.append(_dot(point - left, edge))
        lengths.append(_dot(edge, edge))
    fraction = arena.pack(fractions) * _inverse(_safe(arena.pack(lengths)))
    fraction = fraction.op('ge', 0.).where(fraction, 0.)
    fraction = fraction.op('ge', 1.).where(fraction.op('fill', 1.), fraction)
    return normal, target, fraction, _not(squared.op('le', 0.))


def _exit(start, target):
    outside = target.op('lt', 0.)
    times = outside.where(start * _inverse(_safe(start - target)), 2.)
    best = times.col(0)
    earlier = best > times.col(1)
    best = earlier.where(times.col(1), best)
    last = best > times.col(2)
    best = last.where(times.col(2), best)
    exits = best.op('lt', 2.)
    slots = [_not(earlier) * _not(last), earlier * _not(last), last]
    return exits, slots, start + best * (target - start)


def _walk(model, current, start, usable, target, fraction):
    """Each hop consumes one previously unseen face or terminates the lane."""
    arena = target.arena
    cx = arena.cx
    count = len(model.triangles)
    visited = current.op('fill', 0.)
    located = current.op('fill', 0.)
    boundary = current.op('fill', 0.)
    weights = target.op('fill', 0.)
    mark = len(arena.temps)
    for _ in range(count):
        active = current * usable
        cx.issue('add', visited.tile, visited.tile, active.tile)
        exits, slots, hit = _exit(start, target)
        inside = active * _not(exits)
        cx.issue('add', located.tile, located.tile, inside.tile)
        cx.issue('copy_if', weights.tile, target.tile, inside.expand(count, 3).tile)
        following = current.op('fill', 0.)
        mapped = target.op('fill', 0.)
        for slot, chosen in enumerate(slots):
            crossing = active * exits * chosen
            left, right = (slot + 1) % 3, (slot + 2) % 3
            clipped = {left: -fraction.col(slot) + 1., right: fraction.col(slot)}
            for source, neighbor in enumerate(model.adjacency[:, slot]):
                mask = crossing.part(source, 1)
                dest = source if neighbor < 0 else int(neighbor)
                if neighbor < 0:
                    stop = mask
                    cx.issue('copy_if', boundary.tile.rows(source, 1), mask.tile, mask.tile)
                else:
                    seen = visited.part(dest, 1)
                    stop = mask * seen
                    advance = mask * _not(seen)
                    cx.issue('copy_if', following.tile.rows(dest, 1), advance.tile, advance.tile)
                cx.issue('copy_if', located.tile.rows(dest, 1), stop.tile, stop.tile)
                for col in (left, right):
                    index = col if neighbor < 0 else list(model.triangles[dest]).index(model.triangles[source, col])
                    cx.issue('copy_if', weights.tile.rows(dest, 1).cols(index), clipped[col].tile.rows(source, 1),
                             stop.tile)
                    if neighbor >= 0:
                        cx.issue('copy_if', mapped.tile.rows(dest, 1).cols(index), hit.tile.rows(source, 1).cols(col),
                                 advance.tile)
        current, start = following, mapped
        arena.trim(mark, (current, start))
    return located, weights, boundary.total()


def _project(model, row, fields, state, mass, valid, ids, final):
    arena = state.arena
    cx = arena.cx
    point = int(model.points[row])
    position = state.part(point, 1)
    vertices = [_gather(state, indices) for indices in model.triangles.T]
    normal, target, fraction, usable = _geometry(vertices, position)
    for indices in model.triangles.T:
        usable = usable * _gather(valid, indices)
    for index in np.flatnonzero((model.triangles == point).any(axis=1)):
        part = usable.tile.rows(int(index), 1)
        cx.issue('fill', part, part, 0.)
    face = fields['face'].part(row, 1)
    bary = fields['weights'].part(row, 1)
    current = abs(ids - face.op('copy')).op('lt', .5)
    located, weights, boundary = _walk(model, current, bary, usable, target, fraction)
    cx.issue('copy', face.tile, ((located * (ids + 1.)).total() + -1.).tile)
    cx.issue('copy', bary.tile, weights.total().tile)
    anchor = vertices[0] * weights.col(0)
    mobility = [_gather(mass, indices) * weights.col(index) for index, indices in enumerate(model.triangles.T)]
    for index in (1, 2):
        anchor = anchor + vertices[index] * weights.col(index)
    anchor = located.where(anchor, 0.).total()
    point_mass = mass.part(point, 1)
    response = point_mass + _dot(arena.pack(mobility), weights).total()
    movable = located.total() * _not(response.op('le', 0.))
    if final:
        for name, value in (('anchor', anchor), ('boundary', boundary), ('no_response', _not(movable))):
            cx.issue('copy', fields[name].tile.rows(row, 1), value.tile)
        return
    direction = located.where(normal, 0.).total()
    multiplier = fields['multiplier'].part(row, 1)
    offset = position - anchor
    alpha = fields['alpha'].part(row, 1)
    residual = _dot(direction, offset + multiplier * alpha)
    change = movable.where(direction * (-residual * _inverse(_safe(response + alpha))), 0.)
    cx.issue('add', multiplier.tile, multiplier.tile, change.tile)
    if model.lock_edge:
        tangent = offset - direction * _dot(direction, offset)
        change = change - (boundary * movable).where(tangent * _inverse(_safe(response)), 0.)
    moving = movable * _not(point_mass.op('le', 0.))
    cx.issue('copy_if', position.tile, (position + point_mass * change).tile, moving.expand(1, 3).tile)
    for indices, share, vertex in zip(model.triangles.T, mobility, vertices, strict=True):
        updated = vertex - share * change
        moving = _not(share.op('le', 0.)).expand(len(indices), 3)
        for index, node in enumerate(indices):
            cx.issue('copy_if', state.tile.rows(int(node), 1), updated.tile.rows(index, 1), moving.tile.rows(index, 1))


def emit(cx, model, constants=()):
    arena = _Arena(cx)
    fields = {name: _Tile(arena, tile) for name, tile in cx.fields.items()}
    valid = fields['valid'].op('copy')
    mass = valid.where(fields['inv_mass'], 0.)
    dynamic = _not(mass.op('le', 0.))
    dt = fields['timestep']
    original = fields['initial_position']
    speed = fields['initial_velocity'] + dt * fields['acceleration']
    predicted = valid.where(dynamic.where(original + dt * speed, original), 0.)
    state = fields['position']
    cx.issue('copy', state.tile, predicted.tile)
    cx.issue('copy', fields['predicted_position'].tile, predicted.tile)
    active = fields['constraint_valid'].op('copy') * _gather(valid, model.points)
    cx.issue('copy', fields['face'].tile, active.where(fields['initial_face'].op('copy'), -1.).tile)
    cx.issue('copy', fields['weights'].tile, active.where(fields['initial_weights'], 0.).tile)
    cx.issue('fill', fields['multiplier'].tile, fields['multiplier'].tile, 0.)
    fields['alpha'] = active.where(fields['compliance'], 0.) * _inverse(dt * dt)
    ids = arena.temp(len(model.triangles), 1)
    for index in range(len(model.triangles)):
        part = ids.tile.rows(index, 1)
        cx.issue('fill', part, part, float(index))
    mark = len(arena.temps)
    for sweep in range(model.iterations + 1):
        for row in range(len(model.points)):
            _project(model, row, fields, state, mass, valid, ids, sweep == model.iterations)
            arena.trim(mark)
    recovered = dynamic.where((state - original) * _inverse(dt), 0.)
    cx.issue('copy', fields['velocity'].tile, recovered.tile)
    arena.trim(0)


def build(model, G=1):
    _validate(model)
    cx = conv.Context(G)
    particles = model.particles
    rows = len(model.points)
    sizes = (1, particles, particles, particles, particles, rows, rows, rows, particles, rows,
             particles, particles, particles, rows, rows, rows, rows, rows, rows)
    widths = (1, 3, 3, 3, 1, 1, 3, 1, 1, 1, 3, 3, 3, 1, 3, 3, 3, 1, 1)
    integers = {'initial_face', 'valid', 'constraint_valid', 'face', 'boundary', 'no_response'}
    for name, size, width in zip(BINDING.reads + BINDING.writes, sizes, widths, strict=True):
        cx.fields[name] = cx.temp(size, width, nl.int32 if name in integers else nl.float32)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def slider(dt, position, velocity, acceleration, mass, face, weights, compliance, valid, enabled):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((dt, position, velocity, acceleration, mass, face, weights, compliance, valid,
                                       enabled)):
            nisa.dma_copy(dst=slots[index], src=field)
        _solver_linesearch.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6], result[7], result[8]

    inputs = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       slider, shapes[:len(inputs)], inputs)


def pbd_surface_slider(timestep, position, velocity, acceleration, inv_mass, points, triangles, adjacency,
                       face, weights, compliance, valid, constraint_valid, iterations, lock_edge=True):
    """Run the NKI simulator and unpack the nine logical slider fields."""
    model, data = prepare(timestep, position, velocity, acceleration, inv_mass, points, triangles, adjacency,
                          face, weights, compliance, valid, constraint_valid, iterations, lock_edge)
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    result = []
    for index, name in enumerate(kernel.writes):
        size = position.shape[1] if index < 3 else len(points)
        dtype = {'face': np.int32, 'boundary': bool, 'no_response': bool}.get(name, np.float32)
        shape = (data.nenv, size, 3) if dtype == np.float32 else (data.nenv, size)
        if batches:
            field = np.concatenate([batch[index] for batch in batches])[:data.nenv, 0, :size]
            result.append(field.reshape(shape).astype(dtype, copy=False))
        else:
            result.append(np.empty(shape, dtype))
    return SurfaceSlider(*result)
