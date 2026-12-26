"""Moving, two-sided cloth triangles with static connectivity and runtime boundary data."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothForcedConvection(NamedTuple):
    area: np.ndarray
    normal: np.ndarray
    valid: np.ndarray
    relative_wind: np.ndarray
    speed: np.ndarray
    coefficient: np.ndarray
    side_power: np.ndarray
    node_power: np.ndarray
    fixed_power: np.ndarray
    temperature: np.ndarray
    air_heat: np.ndarray
    thermostat_heat: np.ndarray


BINDING = Binding('cloth_forced_convection', (
    'position', 'velocity', 'temperature', 'heat_capacity', 'wind', 'ambient', 'still_coeff', 'speed_coeff',
    'dt', 'fixed',
), ClothForcedConvection._fields)


def _sum(cx, terms):
    if len(terms) == 1:
        return cx.binary('copy', terms[0])
    total = cx.binary('add', terms[0], terms[1])
    for term in terms[2:]:
        cx.issue('add', total, total, term)
    return total


def _reservoir(cx, power, dt):
    total = _sum(cx, [power.rows(row, 1) for row in range(power.shape[0])])
    for col in range(total.shape[1]):
        cx.issue('mul', total.cols(col), total.cols(col), dt)
    cx.issue('neg', total, total)
    return total


def _geometry(cx, position, faces):
    origin, first, second = (gather_static(cx, position, indices) for indices in faces.T)
    cx.issue('sub', first, first, origin)
    cx.issue('sub', second, second, origin)
    cross = emit_cross(cx, first, second)
    _release(cx, origin, first, second)
    length = _norm(cx, cross)
    area = cx.binary('scale', length, 0.5)
    zero = cx.binary('fill', area, 0.)
    valid = cx.binary('greater', area, zero)
    inverse = emit_recip_or(cx, length, valid, 0.)
    normal = _scale(cx, inverse, cross)
    _release(cx, zero, length, inverse, cross)
    return area, normal, valid


def _side(cx, velocities, temperatures, area, valid, wind, ambient, still, slope):
    differences = [cx.binary('sub', wind, velocity) for velocity in velocities]
    relative = _sum(cx, differences)
    _release(cx, *differences)
    cx.issue('scale', relative, relative, 1 / 3)
    masked = _scale(cx, valid, relative)
    cx.release(relative)
    speed = _norm(cx, masked)
    coefficient = cx.binary('mul', slope, speed)
    cx.issue('add', coefficient, coefficient, still)
    cx.issue('mul', coefficient, coefficient, valid)
    transfer = cx.binary('mul', area, coefficient)
    loads = [cx.binary('sub', ambient, temperature) for temperature in temperatures]
    total = _sum(cx, loads)
    for load in loads:
        cx.issue('add', load, load, total)
        cx.issue('mul', load, load, transfer)
        cx.issue('scale', load, load, 1 / 12)
    _release(cx, total, transfer)
    return masked, speed, coefficient, _sum(cx, loads), loads


def emit(cx, faces, position, velocity, temperature, capacity, wind, ambient, still, slope, dt, fixed):
    """Borrow resident inputs; assemble corner contributions in face-major order."""
    area, normal, valid = _geometry(cx, position, faces)
    velocities = [gather_static(cx, velocity, indices) for indices in faces.T]
    temperatures = [gather_static(cx, temperature, indices) for indices in faces.T]
    relative, speed, coefficient, side_power = (cx.temp(len(faces), width) for width in (6, 2, 2, 2))
    for side in range(2):
        values = _side(cx, velocities, temperatures, area, valid, wind.cols(3 * side, 3),
                       ambient.cols(side), still.cols(side), slope.cols(side))
        for target, value in zip((relative, speed, coefficient, side_power), values[:4], strict=True):
            width = value.shape[1]
            cx.issue('copy', target.cols(side * width, width), value)
            cx.release(value)
        if side == 0:
            corners = values[-1]
        else:
            for corner, load in zip(corners, values[-1], strict=True):
                cx.issue('add', corner, corner, load)
                cx.release(load)
    _release(cx, *velocities, *temperatures)
    power = cx.binary('fill', temperature, 0.)
    for row, face in enumerate(faces):
        for vertex, corner in zip(face, corners, strict=True):
            node = power.rows(int(vertex), 1)
            cx.issue('add', node, node, corner.rows(row, 1))
    _release(cx, *corners)
    negative = cx.binary('neg', power)
    reaction = cx.select(fixed, negative, 0.)
    cx.release(negative)
    heat = cx.binary('mul_rows', power, dt)
    magnitude = cx.binary('abs', heat)
    active = cx.binary('ge', magnitude, 2.**-149)
    zero = cx.binary('fill', heat, 0.)
    cx.issue('copy_if', active, zero, fixed)
    safe = cx.select(active, capacity, 1.)
    change = emit_div(cx, heat, safe)
    cx.issue('add', change, change, temperature)
    updated = cx.select(active, change, temperature)
    _release(cx, heat, magnitude, active, zero, safe, change)
    return (area, normal, valid, relative, speed, coefficient, side_power, power, reaction, updated,
            _reservoir(cx, side_power, dt), _reservoir(cx, reaction, dt))


def build(m=None, G=1, *, faces, vertices):
    """Specialize only the shared triangle indices, vertex count and batch width."""
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if any(not 0 <= index < vertices for index in faces.flat):
        raise IndexError('face vertex out of bounds')
    if m is not None:
        key = (__name__, G, vertices, tuple(map(tuple, faces)))
        return m.cache(key, lambda: build(G=G, faces=faces, vertices=vertices))
    cx = Context(G)
    if not len(faces):
        faces = np.zeros((1, 3), np.int32)
        vertices = max(1, vertices)
    count = len(faces)
    sizes = ((vertices, 3), (vertices, 3), (vertices, 1), (vertices, 1), (count, 6),
             (count, 2), (count, 2), (count, 2), (1, 1), (vertices, 1))
    inputs = [cx.temp(*size) for size in sizes[:-1]] + [cx.temp(*sizes[-1], nl.int32)]
    indices = tuple(tile.slot for tile in emit(cx, faces, *inputs))
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    shapes, ops, dtypes = tuple(cx.shapes), tuple(cx.ops), tuple(cx.dtypes)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(position, velocity, temperature, heat_capacity, wind, ambient, still_coeff, speed_coeff, dt, fixed):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (position, velocity, temperature, heat_capacity, wind, ambient, still_coeff, speed_coeff, dt, fixed)
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)], (np.float32,) * (len(inputs) - 1) + (np.int32,))


def cloth_forced_convection(position, velocity, faces, temperature, heat_capacity, wind, ambient,
                            still_coeff, speed_coeff, dt, fixed=False, *, G=1):
    """Simulate float32 cloth batches; broadcast side fields over (environment, face, side)."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected node states (env, vertex, 3)')
    if temperature.shape != position.shape[:2] or np.shape(wind)[-1:] != (3,):
        raise ValueError('expected node temperatures and xyz wind')
    if any(value.dtype != np.float32 for value in (position, velocity, temperature)):
        raise TypeError('expected float32 states')
    nenv, vertices = temperature.shape
    count = len(faces)
    sides = (nenv, count, 2)

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    data = SimpleNamespace(nenv=nenv, position=position, velocity=velocity, temperature=temperature,
                           heat_capacity=field(heat_capacity, temperature.shape), wind=field(wind, sides + (3,)),
                           ambient=field(ambient, sides), still_coeff=field(still_coeff, sides),
                           speed_coeff=field(speed_coeff, sides), dt=field(dt, (nenv,)), fixed=fixed)
    if not all(np.isfinite(getattr(data, name)).all() for name in BINDING.reads):
        raise ValueError('expected finite inputs')
    if any(value < 0 or (value == 0 and not pin)
           for value, pin in zip(data.heat_capacity.flat, fixed.flat, strict=True)):
        raise ValueError('expected positive free capacity and nonnegative fixed capacity')
    if any(value < 0 for array in (data.dt, data.still_coeff, data.speed_coeff) for value in array.flat):
        raise ValueError('expected nonnegative dt and transfer coefficients')
    program = build(G=G, faces=faces, vertices=vertices)
    if not count:
        for name, shape in zip(program.reads, program.shapes, strict=True):
            if 0 in getattr(data, name).shape[1:]:
                setattr(data, name, np.zeros((nenv, *shape[2:]), np.float32))
    tails = ((count,), (count, 3), (count,), (count, 2, 3), (count, 2), (count, 2), (count, 2),
             (vertices,), (vertices,), (vertices,), (2,), ())
    outputs = ClothForcedConvection(*(np.empty((nenv, *tail), bool if name == 'valid' else np.float32)
                                      for name, tail in zip(BINDING.writes, tails, strict=True)))
    batch_size = 128 * G
    for batch, args in enumerate(program.batches(data)):
        start = batch * batch_size
        for target, result in zip(outputs, program.simulate_batch(*args), strict=True):
            chunk = target[start:start + batch_size]
            if chunk.size:
                chunk[:] = result.reshape(batch_size, *target.shape[1:])[:len(chunk)]
    return outputs
