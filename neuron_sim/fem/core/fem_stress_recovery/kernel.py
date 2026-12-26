"""Spatial stress recovery on a fixed tetrahedral mesh with runtime element state."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3, emit_mat_mat, emit_mat_t, emit_mat_vec
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class FemStressRecovery(NamedTuple):
    element_stress: np.ndarray
    element_valid: np.ndarray
    materials: np.ndarray
    node_volume: np.ndarray
    node_stress: np.ndarray
    node_valid: np.ndarray
    point_stress: np.ndarray
    point_valid: np.ndarray
    traction: np.ndarray
    normal_traction: np.ndarray
    tangential_traction: np.ndarray
    traction_valid: np.ndarray


BINDING = Binding('fem_stress_recovery', ('volume', 'gradient', 'first_piola', 'valid', 'weights', 'normal'),
                  tuple(name for name in FemStressRecovery._fields if name != 'materials'))


def _finite(cx, tile):
    magnitude = cx.binary('mask_bits', tile, 0x7fffffff)
    flags = cx.binary('lt', magnitude, float('inf'))
    cx.release(magnitude)
    if tile.shape[1] == 1:
        return flags
    result = cx.temp(tile.shape[0], 1)
    cx.issue('min_cols', result, flags)
    cx.release(flags)
    return result


def _positive(cx, tile):
    zero = cx.binary('fill', tile, 0.)
    result = cx.binary('greater', tile, zero)
    cx.release(zero)
    return result


def _masked(cx, tile, mask):
    result = cx.binary('fill', tile, 0.)
    for col in range(tile.shape[1]):
        cx.issue('copy_if', result.cols(col), tile.cols(col), mask)
    return result


def _scale(cx, tile, factor):
    result = cx.temp(*tile.shape)
    for col in range(tile.shape[1]):
        cx.issue('mul', result.cols(col), tile.cols(col), factor)
    return result


def _elements(cx, volume, gradient, first_piola, valid):
    mask = _positive(cx, volume)
    enabled = cx.binary('copy', valid)
    cx.issue('mul', mask, mask, enabled)
    cx.release(enabled)
    for source in (volume, gradient, first_piola):
        finite = _finite(cx, source)
        cx.issue('mul', mask, mask, finite)
        cx.release(finite)
    clean = _masked(cx, gradient, mask)
    transpose = emit_mat_t(cx, clean)
    cx.release(clean)
    cofactor = emit_cross(cx, transpose.cols(3, 3), transpose.cols(6, 3))
    jacobian = emit_dot3(cx, transpose.cols(0, 3), cofactor)
    cx.release(cofactor)
    for check in (_positive, _finite):
        flag = check(cx, jacobian)
        cx.issue('mul', mask, mask, flag)
        cx.release(flag)
    piola = _masked(cx, first_piola, mask)
    product = emit_mat_mat(cx, piola, transpose)
    cx.release(piola)
    cx.release(transpose)
    inverse = emit_recip_or(cx, jacobian, mask, 0.)
    stress = _scale(cx, product, inverse)
    cx.release(inverse)
    cx.release(product)
    current = cx.select(mask, volume, 0.)
    determinant = cx.select(mask, jacobian, 0.)
    cx.issue('mul', current, current, determinant)
    cx.release(determinant)
    cx.release(jacobian)
    return stress, mask, current


def _nodes(cx, patches, count, stress, current):
    weighted = _scale(cx, stress, current)
    total = cx.temp(count, 1)
    sums = cx.temp(count, 9)
    for target, source in ((total, current), (sums, weighted)):
        cx.issue('fill', target, target, 0.)
        for cell, corners in enumerate(patches):
            for index in corners:
                scatter_add_static(cx, target, [index], source.rows(cell, 1))
    cx.release(weighted)
    supported = _positive(cx, total)
    inverse = emit_recip_or(cx, total, supported, 0.)
    nodal = _scale(cx, sums, inverse)
    cx.release(sums)
    cx.release(inverse)
    return total, nodal, supported


def _surface(cx, patches, owner, active, nodal, weights):
    cells = [max(0, int(index)) for index in owner]
    bound = gather_static(cx, active, cells)
    for sample, index in enumerate(owner):
        if index < 0:
            row = bound.rows(sample, 1)
            cx.issue('fill', row, row, 0.)
    factors = _masked(cx, weights, bound)
    sums = cx.temp(len(owner), 9)
    cx.issue('fill', sums, sums, 0.)
    for corner in range(4):
        values = gather_static(cx, nodal, [patches[cell][corner] for cell in cells])
        term = _scale(cx, values, factors.cols(corner))
        cx.issue('add', sums, sums, term)
        cx.release(values)
        cx.release(term)
    cx.release(factors)
    point = _masked(cx, sums, bound)
    cx.release(sums)
    return point, bound


def _tractions(cx, point, bound, normal):
    finite = _finite(cx, normal)
    cx.issue('mul', finite, finite, bound)
    clean = _masked(cx, normal, finite)
    cx.release(finite)
    square = emit_dot3(cx, clean, clean)
    valid = _positive(cx, square)
    safe = cx.select(valid, square, 1.)
    cx.release(square)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    direction = _scale(cx, clean, inverse)
    cx.release(clean)
    cx.release(inverse)
    force = emit_mat_vec(cx, point, direction)
    signed = emit_dot3(cx, direction, force)
    tangent = _scale(cx, direction, signed)
    cx.issue('sub', tangent, force, tangent)
    cx.release(direction)
    return force, signed, tangent, valid


def emit(cx, patches, count, owner, volume, gradient, first_piola, valid, weights, normal):
    """Borrow six frame tiles; patches maps each local corner to a node/material row."""
    stress, active, current = _elements(cx, volume, gradient, first_piola, valid)
    total, nodal, supported = _nodes(cx, patches, count, stress, current)
    cx.release(current)
    point, bound = _surface(cx, patches, owner, active, nodal, weights)
    outputs = [stress, active, total, nodal, supported, point, bound, *_tractions(cx, point, bound, normal)]
    for index, tile in enumerate(outputs):
        if BINDING.writes[index].endswith('_valid'):
            outputs[index] = cx.temp(*tile.shape, nl.int32)
            cx.issue('copy', outputs[index], tile)
            cx.release(tile)
    return outputs


@dataclass(kw_only=True)
class RecoveryKernel(Kernel):
    nnode: int
    cells: int
    points: int
    materials: np.ndarray

    def run(self, volume, gradient, first_piola, valid, weights, normal, *, launch=None):
        """Pack a frame and restore logical shapes, including empty mesh or point axes."""
        nenv = len(gradient)
        cells, points = self.cells, self.points
        if gradient.shape != (nenv, cells, 3, 3) or first_piola.shape != gradient.shape:
            raise ValueError('expected gradient and first_piola (env, tet, 3, 3)')
        if volume.shape != (cells,) or weights.shape != (points, 4) or normal.shape != (nenv, points, 3):
            raise ValueError('expected volume (tet,), weights (point, 4), normal (env, point, 3)')
        if any(field.dtype != np.float32 for field in (volume, gradient, first_piola, weights, normal)):
            raise TypeError('expected float32 inputs')
        valid = np.broadcast_to(valid, (nenv, cells))
        if valid.dtype != np.bool_:
            raise TypeError('expected boolean validity')
        fields = (np.broadcast_to(volume, valid.shape), gradient, first_piola, valid,
                  np.broadcast_to(weights, (nenv, points, 4)), normal)
        data = SimpleNamespace(nenv=nenv)
        for name, field, shape in zip(self.reads, fields, self.shapes, strict=True):
            if not field.shape[1]:
                field = np.zeros((nenv, *shape[2:]), field.dtype)
            setattr(data, name, field)
        nodes = (self.nnode, len(self.materials))
        tails = ((cells, 3, 3), (cells,), nodes, (*nodes, 3, 3), nodes, (points, 3, 3), (points,),
                 (points, 3), (points,), (points, 3), (points,))
        result = {name: np.empty((nenv, *tail), bool if name.endswith('_valid') else np.float32)
                  for name, tail in zip(self.writes, tails, strict=True)}
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            outputs = (launch or self.simulate_batch)(*args)
            for target, output in zip(result.values(), outputs, strict=True):
                if target.size:
                    chunk = target[batch * width:(batch + 1) * width]
                    chunk[:] = output.reshape(width, *target.shape[1:])[:len(chunk)]
        return FemStressRecovery(materials=self.materials.copy(), **result)


def build(nnode, tets, material, owner, G=1):
    """Specialize only topology, material IDs and surface ownership, never a frame."""
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if material.shape != (len(tets),) or material.dtype.kind not in 'iu':
        raise ValueError('expected one integer material ID per tet')
    if owner.ndim != 1 or owner.dtype.kind not in 'iu':
        raise ValueError('expected integer owner (point,)')
    if nnode < 0 or (tets < 0).any() or (tets >= nnode).any():
        raise IndexError('node index out of bounds')
    if (owner < -1).any() or (owner >= len(tets)).any():
        raise IndexError('point owner out of bounds')
    materials, slots = np.unique(material, return_inverse=True)
    patches = (tets.astype(int) * len(materials) + slots[:, None]).tolist() or [[0] * 4]
    cells, points = max(1, len(tets)), max(1, len(owner))
    cx = Context(G)
    inputs = (cx.temp(cells, 1), cx.temp(cells, 9), cx.temp(cells, 9), cx.temp(cells, 1, nl.int32),
              cx.temp(points, 4), cx.temp(points, 3))
    outputs = emit(cx, patches, max(1, nnode * len(materials)), owner.tolist() or [-1], *inputs)
    targets = tuple(tile.slot for tile in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(volume, gradient, first_piola, valid, weights, normal):
        tiles = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((volume, gradient, first_piola, valid, weights, normal)):
            nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        results = []
        for slot in targets:
            output = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[slot])
            results.append(output)
        return tuple(results)

    return RecoveryKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                          kernel, shapes[:len(inputs)], (np.float32,) * 3 + (np.int32, np.float32, np.float32),
                          nnode=nnode, cells=len(tets), points=len(owner), materials=materials)


def fem_stress_recovery(nnode, tets, material, volume, gradient, first_piola, valid, owner, weights, normal, *, G=1):
    return build(nnode, tets, material, owner, G).run(volume, gradient, first_piola, valid, weights, normal)
