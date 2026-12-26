"""Current triangular surface loads on a static tetrahedral topology."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding


class FemSurfaceLoad(NamedTuple):
    area_vector: np.ndarray
    external_force: np.ndarray
    total_force: np.ndarray
    total_moment: np.ndarray


BINDING = Binding('fem_surface_load', ('position', 'pressure', 'traction'), FemSurfaceLoad._fields)


def _topology(tets, faces, nnode):
    for indices, width in ((tets, 4), (faces, 3)):
        if indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu':
            raise ValueError(f'expected integer indices with {width} columns')
        if (indices < 0).any() or (indices >= nnode).any():
            raise IndexError('node index out of bounds')
    owners = {}
    for tet in tets.tolist():
        nodes = frozenset(tet)
        if len(nodes) != 4:
            raise ValueError('tetrahedron requires four distinct nodes')
        for node in tet:
            owners.setdefault(nodes - {node}, []).append(node)
    selected, seen = [], set()
    for index, row in enumerate(faces.tolist()):
        key = frozenset(row)
        if key not in owners:
            raise ValueError('declared face is not a tetrahedron face')
        if len(owners[key]) == 1:
            if key in seen:
                raise ValueError('duplicate boundary face')
            seen.add(key)
            selected.append((index, *row, owners[key][0]))
    return selected


def _face_load(cx, position, pressure, traction, selected):
    indices, first, second, third, opposite = zip(*selected, strict=True)
    base = gather_static(cx, position, first)
    left = gather_static(cx, position, second)
    right = gather_static(cx, position, third)
    inward = gather_static(cx, position, opposite)
    for edge in (left, right, inward):
        cx.issue('sub', edge, edge, base)
    normal = emit_cross(cx, left, right)
    _release(cx, base, left, right)
    cx.issue('scale', normal, normal, .5)
    side = emit_dot3(cx, normal, inward)
    cx.release(inward)
    negative = cx.binary('lt', side, 0.)
    zero = cx.binary('fill', side, 0.)
    positive = cx.binary('greater', side, zero)
    sign = cx.binary('sub', negative, positive)
    ordered = cx.binary('ge', side, 0.)
    cx.issue('add', ordered, ordered, negative)
    cx.issue('copy_if', side, sign, ordered)
    _release(cx, negative, zero, positive, sign, ordered)
    outward = _scale(cx, side, normal)
    unit, area = emit_normalize3(cx, normal)
    _release(cx, unit, normal, side)
    density = gather_static(cx, traction, indices)
    load = _scale(cx, area, density)
    pressure_face = gather_static(cx, pressure, indices)
    follower = _scale(cx, pressure_face, outward)
    cx.issue('sub', load, load, follower)
    cx.issue('scale', load, load, 1. / 3.)
    _release(cx, area, density, pressure_face, follower)
    return outward, load


def emit(cx, position, pressure, traction, selected):
    """Return four resident tiles, accumulating in declaration and then node order."""
    vectors = cx.binary('fill', traction, 0.)
    external = cx.binary('fill', position, 0.)
    if selected:
        outward, load = _face_load(cx, position, pressure, traction, selected)
        scatter_static(cx, vectors, [row[0] for row in selected], outward)
        for index, row in enumerate(selected):
            for node in row[1:4]:
                target = external.rows(node, 1)
                cx.issue('add', target, target, load.rows(index, 1))
        _release(cx, outward, load)
    moment = emit_cross(cx, position, external)
    totals = []
    for source in (external, moment):
        total = cx.binary('copy', source.rows(0, 1))
        for node in range(1, source.shape[0]):
            cx.issue('add', total, total, source.rows(node, 1))
        totals.append(total)
    cx.release(moment)
    return vectors, external, *totals


@dataclass(kw_only=True)
class SurfaceKernel(Kernel):
    nface: int
    nnode: int

    def inputs(self, position, pressure, traction):
        if position.ndim != 3 or position.shape[1:] != (self.nnode, 3):
            raise ValueError('expected position (env, node, 3)')
        if position.dtype != np.float32:
            raise TypeError('expected float32 positions')
        shape = (len(position), self.nface)
        pressure = np.broadcast_to(np.asarray(pressure, np.float32), shape)
        traction = np.broadcast_to(np.asarray(traction, np.float32), (*shape, 3))
        if not self.nface:
            pressure = np.zeros((len(position), 1), np.float32)
            traction = np.zeros((len(position), 1, 3), np.float32)
        if not self.nnode:
            position = np.zeros((len(position), 1, 3), np.float32)
        return SimpleNamespace(nenv=len(position), position=position, pressure=pressure, traction=traction)

    def run(self, position, pressure, traction):
        data = self.inputs(position, pressure, traction)
        outputs = FemSurfaceLoad(*(np.empty((data.nenv, *tail), np.float32)
                                   for tail in ((self.nface, 3), (self.nnode, 3), (3,), (3,))))
        width = 128 * self.G
        for batch, ports in enumerate(self.batches(data)):
            start = batch * width
            for target, result in zip(outputs, self.simulate_batch(*ports), strict=True):
                chunk = target[start:start + width]
                rows = target.shape[1] if target.ndim == 3 else 1
                chunk[:] = result.reshape(width, -1, 3)[:len(chunk), :rows].reshape(chunk.shape)
        return outputs


def build(tets, faces, nnode, G=1):
    """Specialize only to connectivity and sizes. Empty axes use one physical row."""
    selected = _topology(tets, faces, nnode)
    cx = Context(G)
    position = cx.temp(max(1, nnode), 3)
    pressure = cx.temp(max(1, len(faces)), 1)
    traction = cx.temp(max(1, len(faces)), 3)
    outputs = tuple(tile.slot for tile in emit(cx, position, pressure, traction, selected))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = 7

    @nki.jit
    def kernel(position, pressure, traction):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=position)
        nisa.dma_copy(dst=slots[1], src=pressure)
        nisa.dma_copy(dst=slots[2], src=traction)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return SurfaceKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                         kernel, shapes[:3], nface=len(faces), nnode=nnode)


def run(tets, faces, position, pressure, traction, *, G=1):
    if position.ndim != 3:
        raise ValueError('expected position (env, node, 3)')
    return build(tets, faces, position.shape[1], G).run(position, pressure, traction)
