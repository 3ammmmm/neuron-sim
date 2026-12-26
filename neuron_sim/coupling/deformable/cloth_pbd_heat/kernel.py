"""Batched NKI heat exchange on a static pair of triangle index tables."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class ThermalNodes(NamedTuple):
    temperature: np.ndarray
    capacity: np.ndarray
    fixed: np.ndarray
    valid: np.ndarray


class ThermalStep(NamedTuple):
    temperature: np.ndarray
    nodal_power: np.ndarray
    fixed_power: np.ndarray


class ClothPbdHeat(NamedTuple):
    cloth: ThermalStep
    pbd: ThermalStep
    area: np.ndarray
    contact_area: np.ndarray
    power: np.ndarray


SIDES = ('cloth', 'pbd')
BINDING = Binding('cloth_pbd_heat', (
    'timestep', 'position', *(f'{side}_{field}' for side in SIDES for field in ThermalNodes._fields),
    'weights', 'fraction', 'resistance', 'valid',
), (*(f'{side}_{field}' for side in SIDES for field in ThermalStep._fields), 'area', 'contact_area', 'power'))


def _area(cx, bindings):
    fields = cx.fields
    enabled = cx.binary('copy', fields['valid'])
    for side, name in enumerate(SIDES):
        for indices in bindings[:, side].T:
            present = gather_static(cx, fields[name + '_valid'], indices)
            cx.issue('mul', enabled, enabled, present)
            cx.release(present)
    vertices = []
    for indices in bindings[:, 0].T:
        vertex = gather_static(cx, fields['position'], indices)
        for axis in range(3):
            value = cx.select(enabled, vertex.cols(axis), 0.)
            cx.issue('copy', vertex.cols(axis), value)
            cx.release(value)
        vertices.append(vertex)
    origin, first, second = vertices
    for edge in (first, second):
        cx.issue('sub', edge, edge, origin)
    normal = emit_cross(cx, first, second)
    _release(cx, *vertices)
    square = emit_dot3(cx, normal, normal)
    cx.release(normal)
    positive = cx.binary('ge', square, 2.**-149)
    safe = cx.select(positive, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    area = cx.binary('mul', square, inverse)
    cx.issue('scale', area, area, .5)
    fraction = cx.select(enabled, fields['fraction'], 0.)
    contact = cx.binary('mul', area, fraction)
    _release(cx, safe, positive, inverse, square, enabled, fraction)
    return area, contact


def _point(cx, indices, temperature, weights, active):
    bary = cx.temp(len(indices), 3)
    values = cx.temp(len(indices), 3)
    for corner, nodes in enumerate(indices.T):
        gathered = gather_static(cx, temperature, nodes)
        for dst, src in ((values, gathered), (bary, weights.cols(corner))):
            target = dst.cols(corner)
            cx.issue('fill', target, target, 0.)
            cx.issue('copy_if', target, src, active)
        cx.release(gathered)
    point = emit_dot3(cx, values, bary)
    cx.release(values)
    return point, bary


def _commit(cx, name, indices, incoming, bary):
    temperature, capacity, fixed, _ = (cx.fields[name + '_' + field] for field in ThermalNodes._fields)
    nodal = cx.binary('fill', temperature, 0.)
    terms = _scale(cx, incoming, bary)
    for row, triangle in enumerate(indices):
        for corner, node in enumerate(triangle):
            target = nodal.rows(int(node), 1)
            cx.issue('add', target, target, terms.rows(row, 1).cols(corner))
    cx.release(terms)
    opposite = cx.binary('neg', nodal)
    balance = cx.select(fixed, opposite, 0.)
    cx.release(opposite)
    magnitude = cx.binary('abs', nodal)
    moving = cx.binary('ge', magnitude, 2.**-149)
    zero = cx.binary('fill', nodal, 0.)
    cx.issue('copy_if', moving, zero, fixed)
    safe = cx.select(moving, capacity, 1.)
    energy = cx.binary('mul_rows', nodal, cx.fields['timestep'])
    delta = emit_div(cx, energy, safe)
    base = cx.select(moving, temperature, 0.)
    cx.issue('add', base, base, delta)
    updated = cx.select(moving, base, temperature)
    _release(cx, magnitude, moving, zero, safe, energy, delta, base)
    return updated, nodal, balance


def emit(cx, bindings):
    area, contact = _area(cx, bindings)
    active = cx.binary('ge', contact, 2.**-149)
    resistance = cx.select(active, cx.fields['resistance'], 1.)
    conductance = emit_div(cx, contact, resistance)
    cx.release(resistance)
    points = [_point(cx, bindings[:, side], cx.fields[name + '_temperature'],
                     cx.fields['weights'].cols(3 * side, 3), active) for side, name in enumerate(SIDES)]
    difference = cx.binary('sub', points[0][0], points[1][0])
    power = cx.binary('mul', conductance, difference)
    _release(cx, active, conductance, difference, points[0][0], points[1][0])
    outgoing = cx.binary('neg', power)
    cloth = _commit(cx, 'cloth', bindings[:, 0], outgoing, points[0][1])
    _release(cx, outgoing, points[0][1])
    pbd = _commit(cx, 'pbd', bindings[:, 1], power, points[1][1])
    cx.release(points[1][1])
    return *cloth, *pbd, area, contact, power


def build(m=None, G=1, *, bindings, ncloth, npbd):
    if bindings.ndim != 3 or bindings.shape[1:] != (2, 3) or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer bindings (C,2,3)')
    for side, count in enumerate((ncloth, npbd)):
        if any(not 0 <= int(node) < count for node in bindings[:, side].flat):
            raise ValueError('node index out of range')
    if m is not None:
        key = (__name__, G, ncloth, npbd, tuple(map(int, bindings.flat)))
        return m.cache(key, lambda: build(G=G, bindings=bindings, ncloth=ncloth, npbd=npbd))
    rows = len(bindings)
    if not rows:
        raise ValueError('empty topology requires a disabled padding row')
    cx = Context(G)
    sizes = [(1, 1), (ncloth, 3), *[(count, 1) for count in (ncloth, npbd) for _ in ThermalNodes._fields],
             (rows, 6), (rows, 1), (rows, 1), (rows, 1)]
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, dtype=nl.int32 if name.endswith(('valid', 'fixed')) else nl.float32)
    inputs = tuple(cx.shapes)
    outputs = tuple(tile.slot for tile in emit(cx, bindings))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(timestep, position, cloth_temperature, cloth_capacity, cloth_fixed, cloth_valid,
               pbd_temperature, pbd_capacity, pbd_fixed, pbd_valid, weights, fraction, resistance, valid):
        args = (timestep, position, cloth_temperature, cloth_capacity, cloth_fixed, cloth_valid,
                pbd_temperature, pbd_capacity, pbd_fixed, pbd_valid, weights, fraction, resistance, valid)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, inputs, types)


def cloth_pbd_heat(timestep, position, cloth, pbd, bindings, weights, fraction, resistance, valid, *, G=1):
    """Run the float32 batch on the NKI simulator; topology is static, all fields are runtime inputs."""
    nenv, ncloth = cloth.temperature.shape
    npbd = pbd.temperature.shape[1]
    rows = len(bindings)
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite timestep')
    if position.shape != (nenv, ncloth, 3) or weights.shape != (nenv, rows, 2, 3):
        raise ValueError('invalid position or weight shape')
    if any(field.shape != (nenv, rows) for field in (fraction, resistance, valid)):
        raise ValueError('invalid connection shape')
    for nodes, count in ((cloth, ncloth), (pbd, npbd)):
        if any(field.shape != (nenv, count) for field in nodes):
            raise ValueError('invalid node shape')
    if any(field.dtype != np.float32 for field in (position, *cloth[:2], *pbd[:2], weights, fraction, resistance)):
        raise TypeError('expected float32 inputs')
    if any(field.dtype != np.bool_ for field in (*cloth[2:], *pbd[2:], valid)):
        raise TypeError('expected boolean masks')
    if not rows:
        bindings = np.zeros((1, 2, 3), np.int32)
        weights = np.zeros((nenv, 1, 2, 3), np.float32)
        fraction = resistance = np.zeros((nenv, 1), np.float32)
        valid = np.zeros((nenv, 1), bool)
    program = build(G=G, bindings=bindings, ncloth=ncloth, npbd=npbd)
    fields = (np.broadcast_to(dt, (nenv, 1)), position, *cloth, *pbd, weights, fraction, resistance, valid)
    data = SimpleNamespace(nenv=nenv, **dict(zip(program.reads, fields, strict=True)))
    results = [np.empty((nenv, count), np.float32) for count in (ncloth, npbd, rows) for _ in range(3)]
    for batch, args in enumerate(program.batches(data)):
        for target, output in zip(results, program.simulate_batch(*args), strict=True):
            chunk = target[batch * 128 * G:(batch + 1) * 128 * G]
            chunk[:] = output.reshape(128 * G, -1)[:len(chunk), :target.shape[1]]
    return ClothPbdHeat(ThermalStep(*results[:3]), ThermalStep(*results[3:6]), *results[6:])
