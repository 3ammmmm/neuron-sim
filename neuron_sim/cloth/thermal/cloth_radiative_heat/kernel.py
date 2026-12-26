"""Two-sided cloth radiation with static connectivity and dynamic thermal state."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _release, emit_cross
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothRadiativeHeat(NamedTuple):
    valid: np.ndarray
    area: np.ndarray
    side_power: np.ndarray
    corner_power: np.ndarray
    node_heat: np.ndarray
    external_heat: np.ndarray
    boundary_heat: np.ndarray
    temperature: np.ndarray


BINDING = Binding('cloth_radiative_heat', ('position', 'temperature', 'emissivity', 'radiation_temperature',
                                          'heat_capacity', 'dt', 'fixed'), ClothRadiativeHeat._fields)


def _geometry(cx, position, indices):
    origin, first, second = (gather_static(cx, position, column) for column in indices)
    for edge in (first, second):
        cx.issue('sub', edge, edge, origin)
    cx.release(origin)
    normal = emit_cross(cx, first, second)
    twice = _norm(cx, normal)
    cx.release(normal)
    length = _norm(cx, first)
    other = _norm(cx, second)
    cx.issue('mul', length, length, other)
    cx.issue('scale', length, length, 2.**-23)
    valid = cx.binary('greater', twice, length)
    area = cx.select(valid, twice, 0.)
    cx.issue('scale', area, area, 0.5)
    _release(cx, first, second, length, other, twice)
    return valid, area


def _quadrature():
    yield (1 / 3,) * 3, 9 / 40
    for root in (-15**0.5, 15**0.5):
        repeated = (6 + root) / 21
        for index in range(3):
            shape = [repeated] * 3
            shape[index] = 1 - 2 * repeated
            yield shape, (155 + root) / 1200


def _integrate(cx, area, indices, temperature, emissivity, ambient):
    rows = area.shape[0]
    base, first, second = (gather_static(cx, temperature, column) for column in indices)
    for delta in (first, second):
        cx.issue('sub', delta, delta, base)
    factor = cx.temp(rows, 2)
    for side in range(2):
        cx.issue('scale', factor.cols(side), area, 5.670374419e-8)
    cx.issue('mul', factor, factor, emissivity)
    ambient_sq = cx.binary('mul', ambient)
    sides = cx.binary('fill', ambient, 0.)
    corners = cx.temp(rows, 3)
    cx.issue('fill', corners, corners, 0.)
    sample = cx.temp(rows, 2)
    term = cx.temp(rows, 1)
    for shape, weight in _quadrature():
        cx.issue('scale', term, first, shape[1])
        cx.issue('scale', sample.cols(0), second, shape[2])
        cx.issue('add', term, term, sample.cols(0))
        cx.issue('add', term, base, term)
        for side in range(2):
            cx.issue('copy', sample.cols(side), term)
        flux = cx.binary('sub', ambient, sample)
        total = cx.binary('add', ambient, sample)
        cx.issue('mul', flux, flux, total)
        cx.issue('mul', total, sample, sample)
        cx.issue('add', total, ambient_sq, total)
        cx.issue('mul', flux, flux, total)
        cx.issue('mul', flux, flux, factor)
        cx.issue('scale', flux, flux, weight)
        cx.issue('add', sides, sides, flux)
        cx.issue('add', term, flux.cols(0), flux.cols(1))
        _release(cx, flux, total)
        for index, coefficient in enumerate(shape):
            corner = corners.cols(index)
            cx.issue('scale', sample.cols(0), term, coefficient)
            cx.issue('add', corner, corner, sample.cols(0))
    _release(cx, base, first, second, factor, ambient_sq, sample, term)
    return sides, corners


def emit(cx, faces, position, temperature, emissivity, radiation_temperature, heat_capacity, dt, fixed):
    """Borrow resident inputs, returning eight fresh tiles in binding order."""
    indices = tuple(zip(*faces, strict=True))
    valid, area = _geometry(cx, position, indices)
    sides, corners = _integrate(cx, area, indices, temperature, emissivity, radiation_temperature)
    external = cx.binary('neg', sides)
    for side in range(2):
        column = external.cols(side)
        cx.issue('mul_rows', column, column, dt)
    heat = cx.binary('fill', temperature, 0.)
    for index, column in enumerate(indices):
        share = cx.binary('mul_rows', corners.cols(index), dt)
        scatter_add_static(cx, heat, column, share)
        cx.release(share)
    zero = cx.binary('fill', heat, 0.)
    free = cx.binary('greater', heat_capacity, zero)
    movable = cx.binary('lt', fixed, 0.5)
    cx.issue('mul', free, free, movable)
    cx.release(movable)
    inverse = emit_recip_or(cx, heat_capacity, free, 0.)
    change = cx.binary('mul', heat, inverse)
    cx.issue('add', change, temperature, change)
    updated = cx.select(free, change, temperature)
    boundary = cx.select(free, zero, heat)
    _release(cx, free, inverse, change, zero)
    return valid, area, sides, corners, heat, external, boundary, updated


def build(m=None, G=1, *, faces, vertices):
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if (faces < 0).any() or (faces >= vertices).any():
        raise IndexError('face vertex out of bounds')
    topology = tuple(map(tuple, faces.tolist()))
    if m is not None:
        return m.cache((__name__, G, vertices, topology), lambda: build(G=G, faces=faces, vertices=vertices))
    cx = Context(G)
    count = len(faces)
    inputs = (cx.temp(vertices, 3), cx.temp(vertices, 1), cx.temp(count, 2), cx.temp(count, 2),
              cx.temp(vertices, 1), cx.temp(1, 1), cx.temp(vertices, 1))
    outputs = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(position, temperature, emissivity, radiation_temperature, heat_capacity, dt, fixed):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        args = (position, temperature, emissivity, radiation_temperature, heat_capacity, dt, fixed)
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)])


def cloth_radiative_heat(position, faces, temperature, emissivity, radiation_temperature, heat_capacity, dt,
                         fixed=False, *, G=1):
    """Simulate one explicit float32 step, with the same logical shapes and units as the reference."""
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected positions (env, vertex, 3) and temperatures (env, vertex)')
    if position.dtype != np.float32 or temperature.dtype != np.float32:
        raise TypeError('expected float32 positions and temperatures')
    if not np.isfinite(position).all():
        raise ValueError('expected finite positions')
    nenv, vertices = temperature.shape
    program = build(G=G, faces=faces, vertices=vertices)
    face_shape = (nenv, len(faces))
    sides = (*face_shape, 2)
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    def thermal(value, shape):
        field = np.broadcast_to(np.asarray(value, np.float32), shape)
        if not (np.isfinite(field) & (field >= 0)).all():
            raise ValueError('expected finite nonnegative thermal inputs')
        return field

    data = SimpleNamespace(nenv=nenv, position=position, temperature=thermal(temperature, temperature.shape),
                           emissivity=thermal(emissivity, sides),
                           radiation_temperature=thermal(radiation_temperature, sides),
                           heat_capacity=thermal(heat_capacity, temperature.shape), fixed=fixed,
                           dt=np.broadcast_to(thermal(dt, ()), (nenv,)))
    if (data.emissivity > 1).any():
        raise ValueError('emissivity must not exceed one')
    shapes = (face_shape, face_shape, sides, (*face_shape, 3), temperature.shape, sides,
              temperature.shape, temperature.shape)
    result = ClothRadiativeHeat(*(np.empty(shape, bool if index == 0 else np.float32)
                                  for index, shape in enumerate(shapes)))
    batch = 128 * G
    for index, args in enumerate(program.batches(data)):
        for field, tile in zip(result, program.simulate_batch(*args), strict=True):
            chunk = field[index * batch:(index + 1) * batch]
            chunk[:] = tile.reshape(batch, *field.shape[1:])[:len(chunk)]
    if not (np.isfinite(result.temperature) & (result.temperature >= 0)).all():
        raise ValueError('invalid absolute temperature after radiation step')
    return result
