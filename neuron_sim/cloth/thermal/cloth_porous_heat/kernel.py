"""Standalone pressure-driven heat exchange on a fixed triangle topology."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _release, emit_cross
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothPorousHeat(NamedTuple):
    area: np.ndarray
    valid: np.ndarray
    pressure_jump: np.ndarray
    flux: np.ndarray
    direction: np.ndarray
    face_temperature: np.ndarray
    inlet_temperature: np.ndarray
    outlet_temperature: np.ndarray
    face_heat: np.ndarray
    fluid_heat_minus: np.ndarray
    fluid_heat_plus: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray


BINDING = Binding('cloth_porous_heat', (
    'position', 'temperature', 'heat_capacity', 'pressure_minus', 'pressure_plus',
    'temperature_minus', 'temperature_plus', 'porosity', 'impedance', 'volumetric_heat_capacity',
    'effectiveness', 'dt', 'active'), ClothPorousHeat._fields)


def _area(cx, position, corners, active):
    points = []
    for indices in corners:
        point = gather_static(cx, position, indices)
        for axis in range(3):
            masked = cx.select(active, point.cols(axis), 0.)
            cx.issue('copy', point.cols(axis), masked)
            cx.release(masked)
        points.append(point)
    origin, first, second = points
    cx.issue('sub', first, first, origin)
    cx.issue('sub', second, second, origin)
    normal = emit_cross(cx, first, second)
    _release(cx, *points)
    area = _norm(cx, normal)
    cx.release(normal)
    cx.issue('scale', area, area, 0.5)
    return area


def emit(cx, faces, position, temperature, heat_capacity, pressure_minus, pressure_plus,
         temperature_minus, temperature_plus, porosity, impedance, volumetric_heat_capacity,
         effectiveness, dt, active):
    """Borrow raw resident fields and return thirteen resident result tiles."""
    corners = tuple(zip(*faces, strict=True))
    area = _area(cx, position, corners, active)
    zero = cx.binary('fill', area, 0.)
    valid = cx.binary('greater', area, zero)
    minus = cx.select(valid, pressure_minus, 0.)
    plus = cx.select(valid, pressure_plus, 0.)
    jump = cx.binary('sub', minus, plus)
    _release(cx, minus, plus)
    numerator = cx.select(valid, porosity, 0.)
    cx.issue('mul', numerator, numerator, area)
    cx.issue('mul', numerator, numerator, jump)
    resistance = cx.select(valid, impedance, 1.)
    flux = emit_div(cx, numerator, resistance)
    _release(cx, numerator, resistance)
    forward = cx.binary('greater', flux, zero)
    reverse = cx.binary('lt', flux, 0.)
    direction = cx.binary('sub', forward, reverse)
    inlet = cx.select(forward, temperature_minus, 0.)
    cx.issue('copy_if', inlet, temperature_plus, reverse)

    mean = cx.binary('fill', area, 0.)
    drop = cx.binary('fill', area, 0.)
    for indices in corners:
        raw = gather_static(cx, temperature, indices)
        corner = cx.select(valid, raw, 0.)
        cx.issue('add', mean, mean, corner)
        cx.issue('sub', raw, inlet, corner)
        cx.issue('add', drop, drop, raw)
        _release(cx, raw, corner)
    cx.issue('scale', mean, mean, 1 / 3)
    cx.issue('scale', drop, drop, 1 / 3)
    flowing = cx.binary('add', forward, reverse)
    efficiency = cx.select(flowing, effectiveness, 0.)
    cx.issue('mul', drop, drop, efficiency)
    outlet = cx.binary('sub', inlet, drop)
    _release(cx, efficiency, flowing)

    carried = cx.binary('abs', flux)
    cx.issue('mul_rows', carried, carried, dt)
    fluid = cx.select(valid, volumetric_heat_capacity, 1.)
    cx.issue('mul', carried, carried, fluid)
    face_heat = cx.binary('mul', carried, drop)
    _release(cx, fluid, drop)
    upstream = cx.binary('neg', inlet)
    minus = cx.select(forward, upstream, outlet)
    plus = cx.select(reverse, upstream, outlet)
    cx.issue('mul', minus, minus, carried)
    cx.issue('mul', plus, plus, carried)
    _release(cx, forward, reverse, carried, upstream, zero)

    share = cx.binary('scale', face_heat, 1 / 3)
    node_heat = cx.binary('fill', temperature, 0.)
    for index, face in enumerate(faces):
        for vertex in face:
            scatter_add_static(cx, node_heat, (vertex,), share.rows(index, 1))
    cx.release(share)
    delta = emit_div(cx, node_heat, heat_capacity)
    cx.issue('add', delta, temperature, delta)
    changed = cx.binary('abs', node_heat)
    updated = cx.select(changed, delta, temperature)
    _release(cx, changed, delta)
    return (area, valid, jump, flux, direction, mean, inlet, outlet, face_heat, minus, plus, node_heat, updated)


def build(m=None, G=1, *, faces, nvertex):
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu' or not len(faces):
        raise ValueError('expected nonempty integer faces (face, 3)')
    topology = tuple(map(tuple, faces.tolist()))
    if any(not 0 <= vertex < nvertex for face in topology for vertex in face):
        raise IndexError('face vertex out of bounds')
    if m is not None:
        return m.cache((__name__, G, topology, nvertex), lambda: build(G=G, faces=topology, nvertex=nvertex))
    cx = Context(G)
    inputs = [cx.temp(nvertex, 3), cx.temp(nvertex, 1), cx.temp(nvertex, 1)]
    inputs.extend(cx.temp(1 if name == 'dt' else len(faces), 1) for name in BINDING.reads[3:])
    indices = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(position, temperature, heat_capacity, pressure_minus, pressure_plus, temperature_minus,
               temperature_plus, porosity, impedance, volumetric_heat_capacity, effectiveness, dt, active):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (position, temperature, heat_capacity, pressure_minus, pressure_plus, temperature_minus,
                  temperature_plus, porosity, impedance, volumetric_heat_capacity, effectiveness, dt, active)
        for index in range(len(fields)):
            nisa.dma_copy(dst=slots[index], src=fields[index])
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)])


def cloth_porous_heat(position, faces, temperature, heat_capacity, pressure_minus, pressure_plus,
                      temperature_minus, temperature_plus, porosity, impedance, volumetric_heat_capacity,
                      effectiveness, dt, active=True, *, G=1):
    """Run the NKI simulator on float32 states and broadcastable material fields."""
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected positions (env, vertex, 3) and temperatures (env, vertex)')
    if position.dtype != np.float32 or temperature.dtype != np.float32:
        raise TypeError('expected float32 states')
    if np.asarray(active).dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    nenv, nvertex = temperature.shape
    program = build(G=G, faces=faces, nvertex=nvertex)
    data = SimpleNamespace(nenv=nenv, position=position, temperature=temperature,
                           heat_capacity=np.broadcast_to(heat_capacity, temperature.shape),
                           dt=np.broadcast_to(dt, (nenv,)))
    fields = (pressure_minus, pressure_plus, temperature_minus, temperature_plus, porosity,
              impedance, volumetric_heat_capacity, effectiveness, active)
    for name, value in zip((*program.reads[3:-2], 'active'), fields, strict=True):
        setattr(data, name, np.broadcast_to(value, (nenv, len(faces))))
    results = [np.empty((nenv, nvertex if name in ('node_heat', 'temperature') else len(faces)),
                        {'valid': bool, 'direction': np.int8}.get(name, np.float32)) for name in program.writes]
    for batch, args in enumerate(program.batches(data)):
        start = batch * 128 * G
        for target, output in zip(results, program.simulate_batch(*args), strict=True):
            chunk = target[start:start + 128 * G]
            chunk[:] = output.reshape(128 * G, -1)[:len(chunk)]
    return ClothPorousHeat(*results)
