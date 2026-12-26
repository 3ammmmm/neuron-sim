"""Resident triangle membrane damping with static mesh connectivity."""

from math import isfinite
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _join, _products, _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothMembraneDamping(NamedTuple):
    gradient: np.ndarray
    gradient_rate: np.ndarray
    strain_rate: np.ndarray
    stress: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    dissipation: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_membrane_damping', ('reference', 'position', 'velocity', 'stretch', 'shear', 'active'),
                  ClothMembraneDamping._fields)


def _material(cx, reference, active):
    edges = []
    for offset in (2, 4):
        edge = cx.temp(reference.shape[0], 3)
        cx.issue('sub', edge.cols(0, 2), reference.cols(offset, 2), reference.cols(0, 2))
        cx.issue('fill', edge.cols(2), edge.cols(2), 0.)
        edges.append(edge)
    first, second = edges
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    cx.release(cross)
    magnitude = cx.binary('abs', det)
    threshold, length = _norm(cx, first), _norm(cx, second)
    cx.issue('mul', threshold, threshold, length)
    cx.issue('scale', threshold, threshold, float(np.finfo(np.float32).eps))
    valid = cx.binary('greater', magnitude, threshold)
    cx.issue('mul', valid, valid, active)
    area = cx.select(valid, magnitude, 0.)
    cx.issue('scale', area, area, 0.5)
    _release(cx, magnitude, length, threshold)
    reciprocal = emit_recip_or(cx, det, valid, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    inverse = cx.temp(reference.shape[0], 4)
    for index, component in enumerate((second.cols(1), second.cols(0), first.cols(1), first.cols(0))):
        target = inverse.cols(index)
        cx.issue('fill', target, target, 0.)
        cx.issue('copy_if', target, component, valid)
    cx.issue('neg', inverse.cols(1, 2), inverse.cols(1, 2))
    for index in range(4):
        cx.issue('mul', inverse.cols(index), inverse.cols(index), reciprocal)
    _release(cx, first, second, reciprocal, det)
    return inverse, area, valid


def _transform(cx, vectors, matrix):
    result = []
    for column in range(2):
        vector = cx.temp(matrix.shape[0], 3)
        for axis in range(3):
            _products(cx, vector.cols(axis), ((source.cols(axis), matrix.cols(2 * row + column))
                                              for row, source in enumerate(vectors)))
        result.append(vector)
    return result


def _gradient(cx, state, faces, inverse, valid):
    corners = []
    for indices in zip(*faces, strict=True):
        corner = gather_static(cx, state, indices)
        masked = cx.temp(len(faces), 3)
        cx.issue('fill', masked, masked, 0.)
        for axis in range(3):
            cx.issue('copy_if', masked.cols(axis), corner.cols(axis), valid)
        cx.release(corner)
        corners.append(masked)
    for end in corners[1:]:
        cx.issue('sub', end, end, corners[0])
    columns = _transform(cx, corners[1:], inverse)
    _release(cx, *corners)
    packed = _join(cx, *(column.cols(axis) for axis in range(3) for column in columns))
    return columns, packed


def emit(cx, faces, reference, position, velocity, stretch, shear, active):
    """Borrow inputs and return eight owned tiles in binding order."""
    inverse, area, valid = _material(cx, reference, active)
    tangent, gradient = _gradient(cx, position, faces, inverse, valid)
    speed, gradient_rate = _gradient(cx, velocity, faces, inverse, valid)
    products = [emit_dot3(cx, left, right) for left in tangent for right in speed]
    _release(cx, *speed)
    cx.issue('add', products[1], products[1], products[2])
    cx.issue('scale', products[1], products[1], 0.5)
    rate = _join(cx, products[0], products[1], products[1], products[3])
    _release(cx, *products)
    axial, angular = cx.select(valid, stretch, 0.), cx.select(valid, shear, 0.)
    cx.issue('scale', angular, angular, 2.)
    stress = _join(cx, axial, angular, angular, axial)
    _release(cx, axial, angular)
    cx.issue('mul', stress, stress, rate)
    power = cx.temp(len(faces), 1)
    _products(cx, power, ((stress.cols(index), rate.cols(index)) for index in range(4)))
    cx.issue('mul', power, area, power)

    traction = _transform(cx, tangent, stress)
    _release(cx, *tangent)
    cx.issue('neg', area, area)
    ends = []
    for row in (0, 2):
        force = _scale(cx, inverse.cols(row), traction[0])
        other = _scale(cx, inverse.cols(row + 1), traction[1])
        cx.issue('add', force, force, other)
        ends.append(_scale(cx, area, force))
        _release(cx, force, other)
    _release(cx, *traction, area, inverse)
    origin = cx.binary('add', *ends)
    cx.issue('neg', origin, origin)
    face_force = _join(cx, origin, *ends)
    node_force = cx.temp(*position.shape)
    cx.issue('fill', node_force, node_force, 0.)
    for row, face in enumerate(faces):
        for node, force in zip(face, (origin, *ends), strict=True):
            target = node_force.rows(node, 1)
            cx.issue('add', target, target, force.rows(row, 1))
    _release(cx, origin, *ends)
    return gradient, gradient_rate, rate, stress, face_force, node_force, power, valid


def build(m=None, G=1, *, faces, vertices):
    topology = tuple(tuple(map(int, face)) for face in faces)
    if m is not None:
        return m.cache((__name__, G, topology, vertices), lambda: build(G=G, faces=topology, vertices=vertices))
    cx = Context(G)
    rows = len(topology)
    inputs = (cx.temp(rows, 6), cx.temp(vertices, 3), cx.temp(vertices, 3), *(cx.temp(rows, 1) for _ in range(3)))
    outputs = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(reference, position, velocity, stretch, shear, active):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((reference, position, velocity, stretch, shear, active)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)])


def cloth_membrane_damping(reference, position, velocity, faces, stretch, shear, active=True, *, G=1):
    """Simulate float32 states (env, vertex, 3) with vertex or corner UVs."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected node states (env, vertex, 3)')
    if any(array.dtype != np.float32 for array in (reference, position, velocity)):
        raise TypeError('expected float32 coordinates and velocities')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    nenv, vertices, _ = position.shape
    if any(not 0 <= index < vertices for index in faces.flat):
        raise IndexError('face vertex out of bounds')
    if reference.shape == (vertices, 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')
    shape = (nenv, len(faces))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')
    stretch, shear = (np.broadcast_to(np.asarray(value, np.float32), shape) for value in (stretch, shear))
    data = SimpleNamespace(nenv=nenv, reference=np.broadcast_to(reference, (*shape, 3, 2)), position=position,
                           velocity=velocity, stretch=stretch, shear=shear, active=active)
    sizes = [(*shape, 3, 2)] * 2 + [(*shape, 2, 2)] * 2 + [(*shape, 3, 3), position.shape, shape, shape]
    fields = [np.zeros(size, np.float32) for size in sizes]
    if nenv and len(faces):
        program = build(G=G, faces=faces, vertices=vertices)
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for field, result in zip(fields, program.simulate_batch(*args), strict=True):
                chunk = field[start:start + 128 * G]
                chunk[:] = result.reshape(128 * G, *field.shape[1:])[:len(chunk)]
    valid = fields[-1].astype(bool)
    for coeff in (stretch, shear):
        if any(not isfinite(value) or value < 0 for value in coeff[valid]):
            raise ValueError('viscosities must be finite and nonnegative')
    return ClothMembraneDamping(*fields[:-1], valid)
