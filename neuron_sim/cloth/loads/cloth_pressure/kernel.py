"""Static closed shells with dynamic pressure loads on resident float32 tiles."""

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
from neuron_sim.primitives.vector_math.kernel import _release, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding


class ClothPressure(NamedTuple):
    chamber: np.ndarray
    face_valid: np.ndarray
    closed: np.ndarray
    volume: np.ndarray
    inverted: np.ndarray
    valid: np.ndarray
    pressure_diff: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray


BINDING = Binding('cloth_pressure', ('position', 'reference_volume', 'coefficient', 'external_pressure', 'active'),
                  ClothPressure._fields[1:])


class Topology(NamedTuple):
    nvertex: int
    faces: tuple
    chamber: tuple
    anchors: tuple


def bind(faces, nvertex):
    """Join opposite half-edges, keeping the first face as each component's root."""
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    triangles = tuple(map(tuple, faces.tolist()))
    parent = list(range(len(triangles)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    edges, seen = {}, set()
    for index, vertices in enumerate(triangles):
        if min(vertices) < 0 or max(vertices) >= nvertex:
            raise IndexError('face vertex out of bounds')
        key = frozenset(vertices)
        if len(key) != 3 or key in seen:
            raise ValueError('degenerate or duplicate triangle')
        seen.add(key)
        for corner, end in enumerate(vertices):
            start = vertices[corner - 1]
            if (start, end) in edges:
                raise ValueError('non-manifold edge or inconsistent winding')
            edges[start, end] = index
            if (end, start) in edges:
                first, second = root(index), root(edges[end, start])
                parent[max(first, second)] = min(first, second)
    if len(edges) != 2 * len({frozenset(edge) for edge in edges}):
        raise ValueError('open cloth topology')
    roots = (index for index, ancestor in enumerate(parent) if ancestor == index)
    labels = {index: label for label, index in enumerate(roots)}
    return Topology(nvertex, triangles, tuple(labels[root(index)] for index in range(len(parent))),
                    tuple(triangles[index][0] for index in labels))


def _geometry(cx, mesh, position, active):
    exponent = cx.binary('mask_bits', position, 0x7f800000)
    cx.issue('le', exponent, exponent, 2.**127)
    finite = cx.temp(mesh.nvertex, 1)
    cx.issue('min_cols', finite, exponent)
    cx.release(exponent)
    points = cx.binary('fill', position, 0.)
    for axis in range(3):
        cx.issue('copy_if', points.cols(axis), position.cols(axis), finite)
    face_valid = cx.binary('copy', active)
    corners = []
    for indices in zip(*mesh.faces, strict=True):
        corners.append(gather_static(cx, points, indices))
        mask = gather_static(cx, finite, indices)
        cx.issue('mul', face_valid, face_valid, mask)
        cx.release(mask)
    cx.release(finite)
    start, first, second = corners
    for edge in (first, second):
        cx.issue('sub', edge, edge, start)
    area = emit_cross(cx, first, second)
    _release(cx, first, second)
    magnitude = cx.binary('abs', area)
    total = cx.temp(len(mesh.faces), 1)
    cx.issue('sum_cols', total, magnitude)
    cx.release(magnitude)
    zero = cx.binary('fill', total, 0.)
    cx.issue('greater', total, total, zero)
    cx.issue('mul', face_valid, face_valid, total)
    _release(cx, total, zero)
    origin = gather_static(cx, points, [mesh.anchors[group] for group in mesh.chamber])
    cx.issue('sub', start, start, origin)
    terms = emit_dot3(cx, start, area)
    _release(cx, points, start, origin)
    return face_valid, area, terms


def _reciprocal(cx, value):
    return cx.binary('recip_exact', value)


def emit(cx, mesh, position, reference_volume, coefficient, external_pressure, active):
    """Borrow five input tiles and return resident outputs in binding order."""
    face_valid, area, terms = _geometry(cx, mesh, position, active)
    closed = cx.binary('fill', reference_volume, 1.)
    for index, group in enumerate(mesh.chamber):
        flag = closed.rows(group, 1)
        cx.issue('mul', flag, flag, face_valid.rows(index, 1))
    accumulated = cx.binary('fill', reference_volume, 0.)
    scatter_add_static(cx, accumulated, mesh.chamber, terms)
    cx.release(terms)
    cx.issue('scale', accumulated, accumulated, 1 / 6)
    volume = cx.select(closed, accumulated, 0.)
    cx.release(accumulated)
    inverted = cx.binary('lt', volume, 0.)
    zero = cx.binary('fill', volume, 0.)
    valid = cx.binary('greater', volume, zero)
    cx.release(zero)
    safe = cx.select(valid, volume, 1.)
    numerator = cx.binary('mul', coefficient, reference_volume)
    pressure = emit_div(cx, numerator, safe, seed=_reciprocal, steps=0)
    _release(cx, numerator, safe)
    cx.issue('sub', pressure, pressure, external_pressure)
    difference = cx.select(valid, pressure, 0.)
    cx.release(pressure)
    loads = gather_static(cx, difference, mesh.chamber)
    cx.issue('scale', area, area, 0.5)
    for axis in range(3):
        cx.issue('mul', area.cols(axis), area.cols(axis), loads)
    cx.release(loads)
    share = cx.binary('scale', area, 1 / 3)
    nodes = cx.binary('fill', position, 0.)
    for index, vertices in enumerate(mesh.faces):
        for vertex in vertices:
            target = nodes.rows(vertex, 1)
            cx.issue('add', target, target, share.rows(index, 1))
    cx.release(share)

    def bits(mask):
        result = cx.temp(*mask.shape, nl.int32)
        cx.issue('copy', result, mask)
        cx.release(mask)
        return result

    return bits(face_valid), bits(closed), volume, bits(inverted), bits(valid), difference, area, nodes


def build(m=None, G=1, *, mesh=None):
    if mesh is None:
        mesh = bind(m.faces, m.nvertex)
    if m is not None:
        return m.cache((__name__, G, mesh), lambda: build(G=G, mesh=mesh))
    if not mesh.faces:
        raise ValueError('a physical batch needs a nonempty mesh')
    cx = Context(G)
    inputs = (cx.temp(mesh.nvertex, 3), *(cx.temp(len(mesh.anchors), 1) for _ in range(3)),
              cx.temp(len(mesh.faces), 1, nl.int32))
    indices = tuple(tile.slot for tile in emit(cx, mesh, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(position, reference_volume, coefficient, external_pressure, active):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=position)
        nisa.dma_copy(dst=slots[1], src=reference_volume)
        nisa.dma_copy(dst=slots[2], src=coefficient)
        nisa.dma_copy(dst=slots[3], src=external_pressure)
        nisa.dma_copy(dst=slots[4], src=active)
        execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:5], (np.float32,) * 4 + (np.int32,))


def cloth_pressure(position, faces, reference_volume, coefficient, external_pressure, active=True, *, G=1):
    """Simulate (environment, vertex, xyz) positions with broadcast material and activity."""
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env, vertex, 3)')
    if position.dtype != np.float32:
        raise TypeError('expected float32 positions')
    count, vertices, _ = position.shape
    mesh = bind(faces, vertices)
    chambers = (count, len(mesh.anchors))
    triangles = (count, len(mesh.faces))
    active = np.broadcast_to(active, triangles)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean activity')
    material = [np.broadcast_to(np.asarray(value, np.float32), chambers)
                for value in (reference_volume, coefficient, external_pressure)]
    if not (material[0] > 0).all():
        raise ValueError('expected positive reference volume')
    data = SimpleNamespace(nenv=count, position=position, reference_volume=material[0], coefficient=material[1],
                           external_pressure=material[2], active=active)
    outputs = (np.empty(triangles, bool), np.empty(chambers, bool), np.empty(chambers, np.float32),
               np.empty(chambers, bool), np.empty(chambers, bool), np.empty(chambers, np.float32),
               np.empty((*triangles, 3), np.float32), np.zeros_like(position))
    if mesh.faces and count:
        program = build(G=G, mesh=mesh)
        batch = 128 * G
        for start, args in zip(range(0, count, batch), program.batches(data), strict=True):
            for host, tile in zip(outputs, program.simulate_batch(*args), strict=True):
                chunk = host[start:start + batch]
                chunk[:] = tile.reshape(batch, *host.shape[1:])[:len(chunk)]
    return ClothPressure(np.asarray(mesh.chamber, np.int64), *outputs)
