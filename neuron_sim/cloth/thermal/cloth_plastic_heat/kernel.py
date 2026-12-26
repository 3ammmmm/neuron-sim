"""Resident UV strain, perfect plastic flow and nodal heat deposition."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _products, _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.cloth.core.surface_tangent_green_strain import emit as emit_green
from neuron_sim.types import Binding


class ClothPlasticHeat(NamedTuple):
    valid: np.ndarray
    strain: np.ndarray
    plastic_strain: np.ndarray
    elastic_strain: np.ndarray
    elastic_energy: np.ndarray
    plastic_work: np.ndarray
    face_heat: np.ndarray
    node_heat: np.ndarray
    boundary_heat: np.ndarray
    temperature: np.ndarray


BINDING = Binding('cloth_plastic_heat', ('reference', 'position', 'temperature', 'heat_capacity', 'stiffness',
                                         'yield_strain', 'heat_fraction', 'plastic_strain', 'active', 'fixed'),
                  ClothPlasticHeat._fields)


def _material_map(cx, reference, active):
    edges = []
    for offset in (2, 4):
        edge = cx.temp(reference.shape[0], 3)
        cx.issue('fill', edge, edge, 0.)
        cx.issue('sub', edge.cols(0, 2), reference.cols(offset, 2), reference.cols(0, 2))
        edges.append(edge)
    first, second = edges
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    cx.release(cross)
    area = cx.binary('abs', det)
    threshold, length = (_norm(cx, edge) for edge in edges)
    cx.issue('mul', threshold, threshold, length)
    cx.issue('scale', threshold, threshold, float(np.finfo(np.float32).eps))
    usable = cx.binary('greater', area, threshold)
    valid = cx.select(active, usable, 0.)
    _release(cx, threshold, length, usable)
    cx.issue('scale', area, area, 0.5)
    reciprocal = emit_recip_or(cx, det, valid, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    inverse = cx.temp(reference.shape[0], 4)
    for index, entry in enumerate((second.cols(1), second.cols(0), first.cols(1), first.cols(0))):
        cx.issue('mul', inverse.cols(index), entry, reciprocal)
    cx.issue('neg', inverse.cols(1, 2), inverse.cols(1, 2))
    _release(cx, first, second, reciprocal, det)
    return inverse, area, valid


def _strain(cx, faces, material, position, valid):
    origin, first, second = (gather_static(cx, position, indices) for indices in zip(*faces, strict=True))
    for edge in (first, second):
        cx.issue('sub', edge, edge, origin)
    cx.release(origin)
    gradient = cx.temp(len(faces), 6)
    for axis in range(3):
        for col in range(2):
            _products(cx, gradient.cols(2 * axis + col), ((first.cols(axis), material.cols(col)),
                                                         (second.cols(axis), material.cols(2 + col))))
    _release(cx, first, second)
    green = emit_green(cx, gradient, valid)
    cx.release(gradient)
    strain = cx.temp(len(faces), 3)
    cx.issue('copy', strain.cols(0), green.cols(0))
    cx.issue('copy', strain.cols(1), green.cols(3))
    cx.issue('scale', strain.cols(2), green.cols(1), 2.)
    cx.release(green)
    return strain


def _flow(cx, strain, history, limit, valid):
    lower = cx.binary('sub', strain, limit)
    exceeds = cx.binary('greater', lower, history)
    candidate = cx.select(exceeds, lower, history)
    _release(cx, lower, exceeds)
    upper = cx.binary('add', strain.cols(2), limit.cols(2))
    reverse = cx.binary('greater', candidate.cols(2), upper)
    cx.issue('copy_if', candidate.cols(2), upper, reverse)
    _release(cx, upper, reverse)
    updated = cx.binary('copy', history)
    elastic = cx.binary('fill', strain, 0.)
    for axis in range(3):
        cx.issue('copy_if', updated.cols(axis), candidate.cols(axis), valid)
    cx.issue('sub', candidate, strain, updated)
    for axis in range(3):
        cx.issue('copy_if', elastic.cols(axis), candidate.cols(axis), valid)
    cx.release(candidate)
    return updated, elastic


def emit(cx, faces, reference, position, temperature, heat_capacity, stiffness, yield_strain,
         heat_fraction, plastic_strain, active, fixed):
    """Borrow input tiles; return ten resident results in binding order."""
    inverse, area, valid = _material_map(cx, reference, active)
    strain = _strain(cx, faces, inverse, position, valid)
    cx.release(inverse)
    updated, elastic = _flow(cx, strain, plastic_strain, yield_strain, valid)
    square = cx.binary('mul', elastic, elastic)
    energy = emit_dot3(cx, stiffness, square)
    cx.release(square)
    cx.issue('mul', energy, energy, area)
    cx.issue('scale', energy, energy, 0.5)
    delta = cx.binary('sub', updated, plastic_strain)
    cx.issue('abs', delta, delta)
    stress = cx.binary('mul', stiffness, yield_strain)
    work = emit_dot3(cx, stress, delta)
    _release(cx, delta, stress)
    cx.issue('mul', work, work, area)
    cx.release(area)
    heat = cx.binary('mul', heat_fraction, work)
    share = cx.binary('scale', heat, 1. / 3.)
    nodes = cx.binary('fill', temperature, 0.)
    for index, face in enumerate(faces):
        for vertex in face:
            target = nodes.rows(vertex, 1)
            cx.issue('add', target, target, share.rows(index, 1))
    cx.release(share)
    held = cx.binary('le', heat_capacity, 0.)
    boundary = cx.select(fixed, nodes, 0.)
    cx.issue('copy_if', boundary, nodes, held)
    warming = cx.binary('greater', nodes, boundary)
    cx.release(held)
    rise = emit_recip_or(cx, heat_capacity, warming, 0.)
    cx.issue('mul', rise, rise, nodes)
    cx.issue('add', rise, rise, temperature)
    warmed = cx.select(warming, rise, temperature)
    _release(cx, rise, warming)
    mask = cx.temp(*valid.shape, nl.int32)
    cx.issue('copy', mask, valid)
    cx.release(valid)
    return mask, strain, updated, elastic, energy, work, heat, nodes, boundary, warmed


def build(m=None, G=1, *, faces, nvertex):
    topology = tuple(tuple(map(int, face)) for face in faces)
    if m is not None:
        return m.cache((__name__, G, topology, nvertex), lambda: build(G=G, faces=topology, nvertex=nvertex))
    cx = Context(G)
    face = (len(topology), 1)
    modes = (len(topology), 3)
    node = (nvertex, 1)
    sizes = ((len(topology), 6), (nvertex, 3), node, node, modes, modes, face, modes, face, node)
    masks = ('active', 'fixed')
    inputs = tuple(cx.temp(*size, nl.int32 if name in masks else nl.float32)
                   for name, size in zip(BINDING.reads, sizes, strict=True))
    indices = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(reference, position, temperature, heat_capacity, stiffness, yield_strain, heat_fraction,
               plastic_strain, active, fixed):
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((reference, position, temperature, heat_capacity, stiffness, yield_strain,
                                        heat_fraction, plastic_strain, active, fixed)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            output = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    dtypes = tuple(np.int32 if name in masks else np.float32 for name in BINDING.reads)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)], dtypes)


def cloth_plastic_heat(reference, position, faces, temperature, heat_capacity, stiffness, yield_strain,
                       heat_fraction, plastic_strain=0, active=True, fixed=False, *, G=1):
    """Simulate one float32 step. UVs and topology are shared across environments."""
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected (env, vertex, 3) positions and (env, vertex) temperatures')
    if any(array.dtype != np.float32 for array in (reference, position, temperature)):
        raise TypeError('expected float32 coordinates and temperatures')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle indices')
    nenv, nvertex = temperature.shape
    if (faces < 0).any() or (faces >= nvertex).any():
        raise IndexError('face vertex out of bounds')
    if reference.shape == (nvertex, 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected vertex or face-corner UV coordinates')
    face = (nenv, len(faces))
    modes = (*face, 3)
    node = temperature.shape

    def field(value, shape):
        array = np.broadcast_to(np.asarray(value, np.float32), shape)
        if not np.isfinite(array).all():
            raise ValueError('expected finite fields')
        return array

    data = SimpleNamespace(nenv=nenv, position=position, temperature=field(temperature, node),
                           reference=np.broadcast_to(reference, (*face, 3, 2)),
                           heat_capacity=field(heat_capacity, node), stiffness=field(stiffness, modes),
                           yield_strain=field(yield_strain, modes), heat_fraction=field(heat_fraction, face),
                           plastic_strain=field(plastic_strain, modes), active=np.broadcast_to(active, face),
                           fixed=np.broadcast_to(fixed, node))
    if data.active.dtype != np.bool_ or data.fixed.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if (any((array < 0).any() for array in (data.heat_capacity, data.stiffness, data.yield_strain,
                                            data.plastic_strain[..., :2], data.heat_fraction))
            or (data.heat_fraction > 1).any()):
        raise ValueError('invalid material or thermal field')
    shapes = (face, modes, modes, modes, face, face, face, node, node, node)
    result = ClothPlasticHeat(*(np.zeros(shape, bool if index == 0 else np.float32)
                                for index, shape in enumerate(shapes)))
    if not nenv or not len(faces):
        result.temperature[:] = temperature
        return result
    program = build(G=G, faces=faces, nvertex=nvertex)
    for batch, args in enumerate(program.batches(data)):
        start = batch * 128 * G
        for dest, output in zip(result, program.simulate_batch(*args), strict=True):
            chunk = dest[start:start + 128 * G]
            chunk[:] = output.reshape(128 * G, *dest.shape[1:])[:len(chunk)]
    return result
