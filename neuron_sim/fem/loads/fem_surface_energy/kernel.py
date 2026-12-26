"""Boundary triangle energy and nodal forces on current float32 positions."""

from collections import Counter, namedtuple
from dataclasses import dataclass
from itertools import combinations
from types import SimpleNamespace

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
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('fem_surface_energy', ('position', 'tension', 'active', 'fixed'),
                  ('area', 'area_gradient', 'energy', 'total_energy', 'face_force', 'internal_force', 'reaction'))
FemSurfaceEnergy = namedtuple('FemSurfaceEnergy', BINDING.writes)


def _interior(tets, faces, nnode):
    for indices, width in ((tets, 4), (faces, 3)):
        if indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu':
            raise ValueError(f'expected integer indices with {width} columns')
        if (indices < 0).any() or (indices >= nnode).any():
            raise IndexError('node index out of bounds')
    owners = Counter()
    for tet in tets.tolist():
        if len(set(tet)) != 4:
            raise ValueError('tetrahedron requires four distinct nodes')
        owners.update(combinations(sorted(tet), 3))
    seen = set()
    interior = []
    for index, face in enumerate(faces.tolist()):
        key = tuple(sorted(face))
        if not owners[key]:
            raise ValueError('declared face is not a tetrahedron face')
        if owners[key] > 1:
            interior.append(index)
        elif key in seen:
            raise ValueError('duplicate boundary face')
        seen.add(key)
    return interior


def emit(cx, position, tension, active, fixed, faces, interior, material=None):
    """Borrow four input tiles; return seven resident outputs in binding order."""
    count = len(faces)
    first, second, third = [gather_static(cx, position, ids) for ids in faces.T]
    along = cx.binary('sub', second, first)
    rising = cx.binary('sub', third, first)
    vector = emit_cross(cx, along, rising)
    square = emit_dot3(cx, vector, vector)
    selected = cx.select(active, square, 0.)
    cx.release(square)
    for index in interior:
        row = selected.rows(index, 1)
        cx.issue('fill', row, row, 0.)
    zero = cx.binary('fill', selected, 0.)
    valid = cx.binary('greater', selected, zero)
    cx.release(zero)
    safe = cx.select(valid, selected, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    area = cx.binary('mul', selected, inverse)
    cx.issue('scale', area, area, 0.5)
    cx.release(selected)
    for axis in range(3):
        cx.issue('mul', vector.cols(axis), vector.cols(axis), inverse)
    cx.release(inverse)
    values = tension if material is None else gather_static(cx, tension, material)
    coefficient = cx.select(valid, values, 0.)
    if material is not None:
        cx.release(values)
    energy = cx.binary('mul', coefficient, area)
    total = cx.temp(1, 1)
    cx.issue('fill', total, total, 0.)
    for index in range(count):
        cx.issue('add', total, total, energy.rows(index, 1))

    opposite = cx.binary('sub', second, third)
    for tile in (first, second, third):
        cx.release(tile)
    cx.issue('neg', along, along)
    cx.issue('neg', coefficient, coefficient)
    gradient = cx.temp(count, 9)
    force = cx.temp(count, 9)
    internal = cx.temp(*position.shape)
    cx.issue('fill', internal, internal, 0.)
    cx.issue('fill', gradient, gradient, 0.)
    for corner, edge in enumerate((opposite, rising, along)):
        derivative = emit_cross(cx, edge, vector)
        cx.release(edge)
        cx.issue('scale', derivative, derivative, 0.5)
        for axis in range(3):
            col = 3 * corner + axis
            cx.issue('copy_if', gradient.cols(col), derivative.cols(axis), valid)
            cx.issue('mul', force.cols(col), gradient.cols(col), coefficient)
        cx.release(derivative)
        scatter_add_static(cx, internal, faces[:, corner], force.cols(3 * corner, 3))
    for tile in (coefficient, vector, valid):
        cx.release(tile)
    reaction = cx.temp(*position.shape)
    cx.issue('fill', reaction, reaction, 0.)
    negative = cx.binary('neg', internal)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), negative.cols(axis), fixed)
    cx.release(negative)
    return FemSurfaceEnergy(area, gradient, energy, total, force, internal, reaction)


@dataclass
class SurfaceKernel(Kernel):
    material: tuple | None = None

    def inputs(self, position, tension, active=True, fixed=False):
        nodes, count = self.shapes[0][2], self.shapes[2][2]
        if position.ndim != 3 or position.shape[1:] != (nodes, 3):
            raise ValueError('expected position (env, node, 3)')
        if position.dtype != np.float32:
            raise TypeError('expected float32 positions')
        shape = (len(position), count)
        active = np.broadcast_to(active, shape)
        fixed = np.broadcast_to(fixed, position.shape[:2])
        if active.dtype != np.bool_ or fixed.dtype != np.bool_:
            raise TypeError('expected boolean active and fixed masks')
        tension = np.asarray(tension, np.float32)
        if self.material is not None:
            if tension.ndim != 1:
                raise ValueError('expected a one-dimensional tension table')
            size = self.shapes[1][2]
            if len(tension) < size:
                raise IndexError('material index out of bounds')
            tension = tension[:size]
        table = np.broadcast_to(tension, (len(position), self.shapes[1][2]))
        return SimpleNamespace(nenv=len(position), position=position, tension=table,
                               active=active, fixed=fixed)

    def run(self, position, tension, active=True, fixed=False):
        data = self.inputs(position, tension, active, fixed)
        face = data.active.shape
        corners = (*face, 3, 3)
        shapes = (face, corners, face, (data.nenv,), corners, position.shape, position.shape)
        result = FemSurfaceEnergy(*(np.empty(shape, np.float32) for shape in shapes))
        if not data.active.size:
            for array in result:
                array.fill(0)
            return result
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for dest, src in zip(result, self.simulate_batch(*args), strict=True):
                chunk = dest[batch * width:(batch + 1) * width]
                chunk[:] = src.reshape(width, *dest.shape[1:])[:len(chunk)]
        invalid = (data.tension < 0) | ~np.isfinite(data.tension)
        if self.material is not None:
            invalid = invalid[:, self.material]
        if invalid[result.area > 0].any():
            raise ValueError('expected finite nonnegative surface tension')
        return result


def build(tets, faces, nnode, G=1, *, material=None):
    """Specialize the incidence graph, including unreferenced nodes in the output."""
    interior = _interior(tets, faces, nnode)
    size = len(faces)
    if material is not None:
        material = np.asarray(material)
        if material.shape != (size,) or material.dtype.kind not in 'iu':
            raise ValueError('expected integer material (face,)')
        if (material < 0).any():
            raise IndexError('material index out of bounds')
        material = tuple(material.tolist())
        size = max(material, default=-1) + 1
    cx = Context(G)
    inputs = (cx.temp(nnode, 3), cx.temp(size, 1), cx.temp(len(faces), 1, nl.int32), cx.temp(nnode, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, faces, interior, material))
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(position, tension, active, fixed):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=position)
        nisa.dma_copy(dst=slots[1], src=tension)
        nisa.dma_copy(dst=slots[2], src=active)
        nisa.dma_copy(dst=slots[3], src=fixed)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return SurfaceKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                         kernel, shapes[:4], (np.float32, np.float32, np.int32, np.int32), material=material)


def fem_surface_energy(tets, faces, position, tension, active=True, fixed=False, *, material=None, G=1):
    return build(tets, faces, position.shape[1], G, material=material).run(position, tension, active, fixed)
