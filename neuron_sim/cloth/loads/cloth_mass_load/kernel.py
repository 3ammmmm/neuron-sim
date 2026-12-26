"""Lumped mass and applied loads on a static triangle mesh."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release, _scale
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _edges, _norm
from neuron_sim.types import Binding


class ClothMassLoad(NamedTuple):
    mass: np.ndarray
    inv_mass: np.ndarray
    body_force: np.ndarray
    face_force: np.ndarray
    fixed_load: np.ndarray


BINDING = Binding('cloth_mass_load', ('reference', 'current', 'density', 'fixed', 'acceleration', 'traction'),
                  ClothMassLoad._fields)


def _geometry(cx, positions, faces):
    triangles = cx.temp(len(faces), 9)
    for row, face in enumerate(faces):
        for corner, vertex in enumerate(face):
            cx.issue('copy', triangles.rows(row, 1).cols(3 * corner, 3), positions.rows(vertex, 1))
    edges = _edges(cx, triangles)
    cx.release(triangles)
    return edges


def _shares(cx, faces, reference, current, density, traction):
    first, second, reference_area = _geometry(cx, reference, faces)
    threshold = _norm(cx, first)
    length = _norm(cx, second)
    _release(cx, first, second)
    cx.issue('scale', threshold, threshold, float(np.finfo(np.float32).eps))
    cx.issue('mul', threshold, threshold, length)
    valid = cx.binary('greater', reference_area, threshold)
    _release(cx, threshold, length)
    cx.issue('scale', reference_area, reference_area, 0.5)
    cx.issue('mul', reference_area, reference_area, density)
    cx.issue('scale', reference_area, reference_area, 1 / 3)
    mass = cx.select(valid, reference_area, 0.)
    cx.release(reference_area)

    first, second, current_area = _geometry(cx, current, faces)
    _release(cx, first, second)
    cx.issue('scale', current_area, current_area, 1 / 6)
    area = cx.select(valid, current_area, 0.)
    force = _scale(cx, area, traction)
    _release(cx, current_area, valid, area)
    return mass, force


def emit(cx, faces, reference, current, density, fixed, acceleration, traction):
    """Borrow resident fields and accumulate in face order, including repeated indices."""
    mass = cx.temp(reference.shape[0], 1)
    force = cx.temp(*reference.shape)
    cx.issue('fill', mass, mass, 0.)
    cx.issue('fill', force, force, 0.)
    if len(faces):
        share, load = _shares(cx, faces, reference, current, density, traction)
        for row, face in enumerate(faces):
            for vertex in face:
                for target, source in ((mass, share), (force, load)):
                    node = target.rows(vertex, 1)
                    cx.issue('add', node, node, source.rows(row, 1))
        _release(cx, share, load)

    zero = cx.binary('fill', mass, 0.)
    active = cx.binary('greater', mass, zero)
    cx.issue('copy_if', active, zero, fixed)
    inverse = emit_recip_or(cx, mass, active, 0.)
    _release(cx, zero, active)
    body = cx.temp(*reference.shape)
    fixed_load = cx.binary('fill', force, 0.)
    for axis in range(3):
        cx.issue('mul_rows', body.cols(axis), mass, acceleration.cols(axis))
        total = cx.binary('add', body.cols(axis), force.cols(axis))
        cx.issue('copy_if', fixed_load.cols(axis), total, fixed)
        cx.release(total)
    return ClothMassLoad(mass, inverse, body, force, fixed_load)


def build(m=None, G=1, *, faces, nvertex):
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if faces.size and (faces.min() < 0 or faces.max() >= nvertex):
        raise IndexError('face vertex out of bounds')
    if m is not None:
        key = (__name__, G, nvertex, tuple(map(tuple, faces.tolist())))
        return m.cache(key, lambda: build(G=G, faces=faces, nvertex=nvertex))
    cx = Context(G)
    rows = max(1, len(faces))
    inputs = (cx.temp(nvertex, 3), cx.temp(nvertex, 3), cx.temp(rows, 1), cx.temp(nvertex, 1, nl.int32),
              cx.temp(1, 3), cx.temp(rows, 3))
    indices = tuple(tile.slot for tile in emit(cx, faces.tolist(), *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(reference, current, density, fixed, acceleration, traction):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((reference, current, density, fixed, acceleration, traction)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    types = tuple(np.int32 if name == 'fixed' else np.float32 for name in BINDING.reads)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)], input_dtypes=types)


def cloth_mass_load(reference, current, faces, density, fixed, acceleration, traction, *, G=1):
    """Simulate float32 (environment, vertex, xyz) positions and broadcast loads."""
    if current.ndim != 3 or current.shape[-1] != 3 or reference.shape not in (current.shape, current.shape[1:]):
        raise ValueError('expected matching vertex positions')
    if reference.dtype != np.float32 or current.dtype != np.float32:
        raise TypeError('expected float32 vertices')
    nenv, nvertex = current.shape[:2]
    program = build(G=G, faces=faces, nvertex=nvertex)
    fixed = np.broadcast_to(fixed, (nenv, nvertex))
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed flags')
    density = np.broadcast_to(np.asarray(density, np.float32), (nenv, len(faces)))
    if (density < 0).any():
        raise ValueError('expected nonnegative area density')
    traction = np.broadcast_to(traction, (nenv, len(faces), 3))
    if not len(faces):
        density = np.zeros((nenv, 1), np.float32)
        traction = np.zeros((nenv, 1, 3), np.float32)
    data = SimpleNamespace(nenv=nenv, reference=np.broadcast_to(reference, current.shape), current=current,
                           density=density, fixed=fixed, acceleration=np.broadcast_to(acceleration, (nenv, 3)),
                           traction=traction)
    outputs = ClothMassLoad(*(np.empty(shape, np.float32) for shape in (current.shape[:2],) * 2 + (current.shape,) * 3))
    if nvertex:
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for target, tile in zip(outputs, program.simulate_batch(*args), strict=True):
                chunk = target[start:start + 128 * G]
                chunk[:] = tile.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    return outputs
