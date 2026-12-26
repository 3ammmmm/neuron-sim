"""Float32 membrane fatigue with static connectivity and resident history."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import (
    CAPACITY,
    CapacityError,
    Context,
    Kernel,
    execute_ops,
    gather_static,
    scatter_add_static,
)
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.cloth.core.surface_tangent_green_strain import emit as emit_green
from neuron_sim.types import Binding


class CyclicHistory(NamedTuple):
    previous: np.ndarray
    direction: np.ndarray
    reversal: np.ndarray
    damage: np.ndarray


class ClothCyclicDamage(NamedTuple):
    strain: np.ndarray
    history: CyclicHistory
    stiffness: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_cyclic_damage', ('reference', 'current', 'material', 'history'),
                  ('response', 'updated', 'node_force'))


def _geometry(cx, reference):
    first, second = [cx.binary('sub', reference.cols(col, 2), reference.cols(0, 2)) for col in (2, 4)]
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    cx.release(cross)
    magnitude = cx.binary('abs', det)
    padded = cx.temp(reference.shape[0], 3)
    cx.issue('fill', padded, padded, 0.)
    lengths = []
    for edge in (first, second):
        cx.issue('copy', padded.cols(0, 2), edge)
        lengths.append(_norm(cx, padded))
    threshold = cx.binary('mul', *lengths)
    cx.issue('scale', threshold, threshold, 2.**-23)
    valid = cx.binary('greater', magnitude, threshold)
    _release(cx, padded, *lengths, threshold)
    reciprocal = emit_recip_or(cx, det, valid, 0., seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    adj = _join(cx, second.cols(1), second.cols(0), first.cols(1), first.cols(0))
    cx.issue('neg', adj.cols(1, 2), adj.cols(1, 2))
    inverse = _scale(cx, reciprocal, adj)
    area = cx.select(valid, magnitude, 0.)
    cx.issue('scale', area, area, -0.5)
    _release(cx, first, second, adj, reciprocal, det, magnitude)
    return inverse, area, valid


def _combine(cx, first, second, left, right):
    result = _scale(cx, left, first)
    other = _scale(cx, right, second)
    cx.issue('add', result, result, other)
    cx.release(other)
    return result


def _gradient(cx, current, faces, inverse, valid):
    mask = _join(cx, valid, valid, valid)
    corners = []
    for indices in zip(*faces, strict=True):
        corner = gather_static(cx, current, indices)
        corners.append(cx.select(mask, corner, 0.))
        cx.release(corner)
    cx.release(mask)
    origin, first, second = corners
    for edge in (first, second):
        cx.issue('sub', edge, edge, origin)
    columns = [_combine(cx, first, second, inverse.cols(col), inverse.cols(col + 2)) for col in (0, 1)]
    _release(cx, *corners)
    gradient = _join(cx, *(column.cols(axis) for axis in range(3) for column in columns))
    green = emit_green(cx, gradient, valid)
    strain = _join(cx, green.cols(0), green.cols(3), green.cols(1))
    cx.issue('scale', strain.cols(2), strain.cols(2), 2.)
    _release(cx, gradient, green)
    return columns, strain


def _advance(cx, strain, valid, material, history):
    mask = _join(cx, valid, valid, valid)
    reset = material.cols(9)
    keep = _join(cx, reset, reset, reset)
    cx.issue('lt', keep, keep, 0.5)
    previous, direction, reversal, damage = fields = [cx.select(keep, history.cols(col, 3), 0.)
                                                    for col in range(0, 12, 3)]
    sample = cx.select(mask, strain, previous)
    rising = cx.binary('greater', sample, previous)
    falling = cx.binary('greater', previous, sample)
    motion = cx.binary('sub', rising, falling)
    turning = cx.binary('mul', motion, direction)
    cx.issue('lt', turning, turning, 0.)
    cx.issue('add', rising, rising, falling)
    cx.issue('copy_if', direction, motion, rising)
    excursion = cx.binary('sub', previous, reversal)
    cx.issue('copy_if', reversal, previous, turning)
    cx.issue('mul', excursion, excursion, excursion)
    cx.issue('mul', excursion, excursion, material.cols(3, 3))
    cx.issue('add', excursion, excursion, damage)
    cx.issue('copy_if', damage, excursion, turning)
    saturated = cx.binary('ge', damage, 1.)
    one = cx.binary('fill', damage, 1.)
    cx.issue('copy_if', damage, one, saturated)
    updated = _join(cx, sample, direction, reversal, damage)
    fraction = cx.binary('sub', one, damage)
    residual = cx.binary('mul', material.cols(6, 3), damage)
    cx.issue('add', fraction, fraction, residual)
    cx.issue('mul', fraction, fraction, material.cols(0, 3))
    stiffness = cx.select(mask, fraction, 0.)
    _release(cx, *fields, mask, keep, sample, rising, falling, motion, turning, excursion,
             saturated, one, fraction, residual)
    return updated, stiffness


def emit(cx, reference, current, material, history, faces):
    """Borrow packed inputs; return response, next history and assembled forces."""
    inverse, area, valid = _geometry(cx, reference)
    columns, strain = _gradient(cx, current, faces, inverse, valid)
    updated, stiffness = _advance(cx, strain, valid, material, history)
    stress = cx.binary('mul', stiffness, strain)
    pulls = [_combine(cx, *columns, stress.cols(left), stress.cols(right)) for left, right in ((0, 2), (2, 1))]
    _release(cx, stress, *columns)
    ends = []
    for col in (0, 2):
        force = _combine(cx, *pulls, inverse.cols(col), inverse.cols(col + 1))
        ends.append(_scale(cx, area, force))
        cx.release(force)
    _release(cx, *pulls, inverse, area)
    origin = cx.binary('add', *ends)
    cx.issue('neg', origin, origin)
    response = _join(cx, strain, stiffness, origin, *ends, valid)
    nodes = cx.temp(*current.shape)
    cx.issue('fill', nodes, nodes, 0.)
    for index, face in enumerate(faces):
        for vertex, force in zip(face, (origin, *ends), strict=True):
            scatter_add_static(cx, nodes, [vertex], force.rows(index, 1))
    _release(cx, origin, *ends, strain, stiffness, valid)
    return response, updated, nodes


def build(m=None, G=1, *, faces, vertices):
    faces = tuple(tuple(map(int, face)) for face in faces)
    if m is not None:
        return m.cache((__name__, G, faces, vertices), lambda: build(G=G, faces=faces, vertices=vertices))
    cx = Context(G)
    rows = len(faces)
    inputs = (cx.temp(rows, 6), cx.temp(vertices, 3), cx.temp(rows, 10), cx.temp(rows, 12))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, faces))
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(reference, current, material, history):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=reference)
        nisa.dma_copy(dst=slots[1], src=current)
        nisa.dma_copy(dst=slots[2], src=material)
        nisa.dma_copy(dst=slots[3], src=history)
        execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index in range(3):
            nisa.dma_copy(dst=result[index], src=slots[outputs[index]])
        return result[0], result[1], result[2]

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:4])


def cloth_cyclic_damage(reference, current, faces, warp, weft, shear, rate, history=None, *,
                        residual=0, reset=False, G=1):
    """Simulate one sample; feed result.history into the next launch without host arithmetic."""
    if current.ndim != 3 or current.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    if current.dtype != np.float32 or reference.dtype != current.dtype:
        raise TypeError('expected float32 coordinates')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    count, vertices = current.shape[:2]
    if (faces < 0).any() or (faces >= vertices).any():
        raise IndexError('face vertex out of bounds')
    if reference.shape == (vertices, 2):
        reference = reference[faces]
    rows = len(faces)
    if reference.shape != (rows, 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')
    shape = (count, rows)
    modes = (*shape, 3)
    reset = np.broadcast_to(reset, shape)
    if reset.dtype != np.bool_:
        raise TypeError('expected boolean reset')
    base = np.stack([np.broadcast_to(value, shape) for value in (warp, weft, shear)], axis=-1)
    material = np.concatenate((base, np.broadcast_to(rate, modes), np.broadcast_to(residual, modes),
                               reset[..., None]), axis=-1).astype(np.float32)
    if not np.isfinite(material).all() or (material < 0).any() or (material[..., 6:9] > 1).any():
        raise ValueError('invalid material parameters')
    if history is None:
        packed = np.zeros((*shape, 12), np.float32)
    else:
        if len(history) != 4 or any(field.shape != modes or field.dtype != np.float32 or
                                    not np.isfinite(field).all() for field in history):
            raise ValueError('expected finite float32 history (env, face, 3)')
        direction, damage = history[1], history[3]
        invalid = ((direction != 0) & (direction != 1) & (direction != -1)) | (damage < 0) | (damage > 1)
        if (invalid & ~reset[..., None]).any():
            raise ValueError('invalid direction or damage')
        packed = np.concatenate(history, axis=-1)
    data = SimpleNamespace(nenv=count, reference=np.broadcast_to(reference, (*shape, 3, 2)),
                           current=current, material=material, history=packed)
    response = np.empty((*shape, 16), np.float32)
    updated = np.empty_like(packed)
    nodes = np.zeros_like(current)
    if count and rows:
        program = build(G=G, faces=faces, vertices=vertices)
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for field, output in zip((response, updated, nodes), program.simulate_batch(*args), strict=True):
                chunk = field[start:start + 128 * G]
                chunk[:] = output.reshape(128 * G, *field.shape[1:])[:len(chunk)]
    return ClothCyclicDamage(response[..., :3], CyclicHistory(*np.split(updated, 4, axis=-1)),
                             response[..., 3:6], response[..., 6:15].reshape(*modes, 3), nodes,
                             response[..., 15].astype(bool))
