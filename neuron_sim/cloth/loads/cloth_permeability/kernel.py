"""Resident moving-screen loads for a fixed triangle topology."""

from math import isfinite
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothPermeability(NamedTuple):
    area: np.ndarray
    normal: np.ndarray
    face_velocity: np.ndarray
    pressure_jump: np.ndarray
    flux: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_permeability', ('position', 'velocity', 'pressure_minus', 'pressure_plus',
                  'flow_minus', 'flow_plus', 'porosity', 'impedance', 'fixed', 'active'), ClothPermeability._fields)


def _masked(cx, vector, mask):
    result = cx.binary('fill', vector, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _corners(cx, values, corners, mask):
    for indices in corners:
        raw = gather_static(cx, values, indices)
        result = _masked(cx, raw, mask)
        cx.release(raw)
        yield result


def emit(cx, faces, position, velocity, pressure_minus, pressure_plus, flow_minus, flow_plus,
         porosity, impedance, fixed, active):
    """Borrow resident inputs and return nine owned tiles in binding order."""
    corners = tuple(zip(*faces, strict=True))
    origin, first, second = _corners(cx, position, corners, active)
    cx.issue('sub', first, first, origin)
    cx.issue('sub', second, second, origin)
    cx.release(origin)
    cross = emit_cross(cx, first, second)
    _release(cx, first, second)
    length = _norm(cx, cross)
    area = cx.binary('scale', length, 0.5)
    zero = cx.binary('fill', area, 0.)
    valid = cx.binary('greater', area, zero)
    cx.release(zero)
    inverse = emit_recip_or(cx, length, valid, 0.)
    normal = _scale(cx, inverse, cross)
    _release(cx, inverse, cross, length)

    centroid, first, second = _corners(cx, velocity, corners, valid)
    cx.issue('add', centroid, centroid, first)
    cx.issue('add', centroid, centroid, second)
    cx.issue('scale', centroid, centroid, 1. / 3.)
    _release(cx, first, second)
    relative = _masked(cx, flow_minus, valid)
    other = _masked(cx, flow_plus, valid)
    cx.issue('add', relative, relative, other)
    cx.release(other)
    cx.issue('scale', relative, relative, 0.5)
    cx.issue('sub', relative, relative, centroid)
    drive = emit_dot3(cx, relative, normal)
    cx.release(relative)
    jump = cx.select(valid, pressure_minus, 0.)
    plus = cx.select(valid, pressure_plus, 0.)
    cx.issue('sub', jump, jump, plus)
    cx.release(plus)
    resistance = cx.select(valid, impedance, 1.)
    cx.issue('mul', drive, drive, resistance)
    cx.issue('add', drive, drive, jump)
    zero = cx.binary('fill', resistance, 0.)
    positive = cx.binary('greater', resistance, zero)
    cx.release(zero)
    inverse = emit_recip_or(cx, resistance, positive, 0.)
    _release(cx, resistance, positive)
    opening = cx.select(valid, porosity, 0.)
    flux = cx.binary('mul', area, opening)
    cx.issue('mul', flux, flux, drive)
    cx.issue('mul', flux, flux, inverse)
    cx.release(inverse)
    cx.issue('sub', opening, valid, opening)
    cx.issue('mul', opening, opening, area)
    cx.issue('mul', opening, opening, drive)
    force = _scale(cx, opening, normal)
    _release(cx, opening, drive)

    nodes = cx.binary('fill', position, 0.)
    share = cx.binary('scale', force, 1. / 3.)
    for indices in corners:
        scatter_add_static(cx, nodes, indices, share)
    cx.release(share)
    reaction = _masked(cx, nodes, fixed)
    cx.issue('neg', reaction, reaction)
    return area, normal, centroid, jump, flux, force, nodes, reaction, valid


def build(m=None, G=1, *, faces=((0, 1, 2),), vertices=3):
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    topology = tuple(map(tuple, faces.tolist()))
    if any(not 0 <= vertex < vertices for face in topology for vertex in face):
        raise IndexError('face vertex out of bounds')
    if m is not None:
        return m.cache((__name__, G, topology, vertices), lambda: build(G=G, faces=topology, vertices=vertices))
    cx = Context(G)
    count = len(topology)
    inputs = [cx.temp(rows, width) for rows, width in (
        (vertices, 3), (vertices, 3), (count, 1), (count, 1), (count, 3), (count, 3),
        (count, 1), (count, 1), (vertices, 1), (count, 1))]
    indices = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(position, velocity, pressure_minus, pressure_plus, flow_minus, flow_plus,
               porosity, impedance, fixed, active):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        args = (position, velocity, pressure_minus, pressure_plus, flow_minus, flow_plus,
                porosity, impedance, fixed, active)
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)])


def cloth_permeability(position, velocity, faces, pressure_minus, pressure_plus, flow_minus, flow_plus,
                       porosity, impedance, fixed=False, active=True, *, G=1):
    """Simulate float32 inputs; only connectivity is static across frames."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node states (env, vertex, 3)')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise TypeError('expected float32 states')
    nenv, vertices = position.shape[:2]
    scalar = (nenv, len(faces))
    vector = (*scalar, 3)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    active = np.broadcast_to(active, scalar)
    if fixed.dtype != np.bool_ or active.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')
    data = SimpleNamespace(nenv=nenv, position=position, velocity=velocity, fixed=fixed, active=active)
    fields = (pressure_minus, pressure_plus, flow_minus, flow_plus, porosity, impedance)
    field_shapes = (scalar, scalar, vector, vector, scalar, scalar)
    for name, value, shape in zip(BINDING.reads[2:8], fields, field_shapes, strict=True):
        setattr(data, name, np.broadcast_to(np.asarray(value, np.float32), shape))
    shapes = (scalar, vector, vector, scalar, scalar, vector, position.shape, position.shape)
    result = ClothPermeability(*(np.zeros(shape, np.float32) for shape in shapes), np.zeros(scalar, bool))
    if len(faces) and nenv:
        program = build(G=G, faces=faces, vertices=vertices)
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for target, output in zip(result, program.simulate_batch(*args), strict=True):
                chunk = target[start:start + 128 * G]
                chunk[:] = output.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    opening, resistance = data.porosity[result.valid], data.impedance[result.valid]
    if (any(not 0 <= value <= 1 for value in opening)
            or any(not (value > 0 and isfinite(value)) for value in resistance)):
        raise ValueError('expected porosity in [0,1] and finite positive impedance')
    return result
