"""Viscous cable hinges and thermal accounting on resident NKI tiles."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class


class CableBendingHeat(NamedTuple):
    hinge_valid: np.ndarray
    angle_rate: np.ndarray
    moment: np.ndarray
    force_start: np.ndarray
    force_middle: np.ndarray
    force_end: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    power: np.ndarray
    hinge_heat: np.ndarray
    node_capacity: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray
    mechanical_work: np.ndarray
    total_heat: np.ndarray


BINDING = Binding('cable_bending_heat', ('position', 'velocity', 'damping', 'heat_capacity', 'temperature', 'dt',
                                         'fixed'), CableBendingHeat._fields)
_CableData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _zeros(cx, rows, width=1, dtype=nl.float32):
    tile = cx.temp(rows, width, dtype)
    cx.issue('fill', tile, tile, 0.)
    return tile


def _difference(cx, source, starts, ends):
    delta = _conv.gather_static(cx, source, ends)
    origin = _conv.gather_static(cx, source, starts)
    cx.issue('sub', delta, delta, origin)
    cx.release(origin)
    return delta


def _scale(cx, vector, factor):
    for axis in range(3):
        cx.issue('mul', vector.cols(axis), vector.cols(axis), factor)


def _sum_nodes(cx, source):
    current = cx.binary('copy', source)
    while current.shape[0] > 1:
        count = current.shape[0]
        half = count // 2
        reduced = cx.binary('add', current.rows(0, half), current.rows(half, half))
        if count % 2:
            cx.issue('add', reduced.rows(0, 1), reduced.rows(0, 1), current.rows(count - 1, 1))
        cx.release(current)
        current = reduced
    return current


def _hinges(cx, starts, ends, velocity):
    fields = cx.fields
    incoming = {node: index for index, node in enumerate(ends)}
    outgoing = {node: index for index, node in enumerate(starts)}
    nodes = [node for node in incoming if node in outgoing]
    if not nodes:
        return
    tangent = _difference(cx, fields['position'], starts, ends)
    undo = _rescale(cx, tangent)
    length, valid = _normalize(cx, tangent, 0.)
    cx.issue('mul', length, length, undo)
    inverse = emit_recip_or(cx, length, valid, 0.)
    for tile in (undo, valid, length):
        cx.release(tile)

    relative = _difference(cx, velocity, starts, ends)
    sides = [[lookup[node] for node in nodes] for lookup in (incoming, outgoing)]
    directions = [_conv.gather_static(cx, tangent, indices) for indices in sides]
    cx.release(tangent)
    axis = emit_cross(cx, *directions)
    sine, defined = _normalize(cx, axis, 4. * float(np.finfo(np.float32).eps))
    _conv.scatter_static(cx, fields['hinge_valid'], nodes, defined)
    cx.release(sine)
    cx.release(defined)
    gradients, rates = [], []
    for indices, direction in zip(sides, directions, strict=True):
        gradient = emit_cross(cx, axis, direction)
        cx.release(direction)
        factor = _conv.gather_static(cx, inverse, indices)
        _scale(cx, gradient, factor)
        cx.release(factor)
        delta = _conv.gather_static(cx, relative, indices)
        rates.append(emit_dot3(cx, gradient, delta))
        gradients.append(gradient)
        cx.release(delta)
    for tile in (axis, inverse, relative):
        cx.release(tile)
    rate = cx.binary('sub', rates[1], rates[0])
    cx.release(rates[0])
    cx.release(rates[1])
    _conv.scatter_static(cx, fields['angle_rate'], nodes, rate)
    damping = _conv.gather_static(cx, fields['damping'], nodes)
    moment = cx.binary('mul', damping, rate)
    cx.release(damping)
    cx.release(rate)
    cx.issue('neg', moment, moment)
    _conv.scatter_static(cx, fields['moment'], nodes, moment)
    for name, gradient in zip(('force_start', 'force_end'), gradients, strict=True):
        _scale(cx, gradient, moment)
        _conv.scatter_static(cx, fields[name], nodes, gradient)
        cx.release(gradient)
    cx.release(moment)


def emit(cx, starts, ends):
    fields = cx.fields
    count = fields['position'].shape[0]
    velocity = cx.binary('copy', fields['velocity'])
    zero = _zeros(cx, count)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), zero, fields['fixed'])
    cx.release(zero)
    fields['hinge_valid'] = _zeros(cx, count, dtype=nl.int32)
    for name in ('angle_rate', 'moment', 'node_capacity'):
        fields[name] = _zeros(cx, count)
    for name in ('force_start', 'force_end', 'reaction'):
        fields[name] = _zeros(cx, count, 3)
    _hinges(cx, starts, ends, velocity)
    middle = cx.binary('add', fields['force_start'], fields['force_end'])
    cx.issue('neg', middle, middle)
    force = cx.binary('copy', middle)
    capacity = fields['node_capacity']
    power = cx.binary('mul', fields['moment'], fields['angle_rate'])
    cx.issue('neg', power, power)
    heat = cx.binary('mul_rows', power, fields['dt'])
    node_heat = cx.binary('scale', heat, 0.5)
    if starts:
        half = cx.binary('scale', fields['heat_capacity'], 0.5)
        _conv.scatter_static(cx, capacity, starts, half)
        _conv.scatter_add_static(cx, capacity, ends, half)
    inverse = emit_recip_or(cx, capacity, capacity, 0.)
    if starts:
        for target, source, name in ((starts, ends, 'force_start'), (ends, starts, 'force_end')):
            contribution = _conv.gather_static(cx, fields[name], source)
            _conv.scatter_add_static(cx, force, target, contribution)
            cx.release(contribution)
            share = _conv.gather_static(cx, inverse, source)
            cx.issue('mul', share, share, half)
            transferred = _conv.gather_static(cx, heat, source)
            cx.issue('scale', transferred, transferred, 0.5)
            cx.issue('mul', transferred, transferred, share)
            _conv.scatter_add_static(cx, node_heat, target, transferred)
            cx.release(share)
            cx.release(transferred)
        cx.release(half)
    rise = cx.binary('mul', node_heat, inverse)
    cx.release(inverse)
    fields['temperature'] = cx.binary('add', fields['temperature'], rise)
    cx.release(rise)
    negative = cx.binary('neg', force)
    for axis in range(3):
        cx.issue('copy_if', fields['reaction'].cols(axis), negative.cols(axis), fields['fixed'])
    cx.release(negative)
    products = emit_dot3(cx, force, velocity)
    cx.release(velocity)
    work = _sum_nodes(cx, products)
    cx.release(products)
    cx.issue('mul', work, work, fields['dt'])
    fields.update(force_middle=middle, node_force=force, power=power, hinge_heat=heat, node_heat=node_heat,
                  mechanical_work=work, total_heat=_sum_nodes(cx, node_heat))


def build(nnode, edges, G=1):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    starts, ends = edges.T.tolist()
    for indices in (starts, ends):
        if any(node < 0 or node >= nnode for node in indices) or len(set(indices)) != len(indices):
            raise ValueError('expected unique in-range starts and ends')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = {'heat_capacity': max(1, len(edges)), 'dt': 1}.get(name, nnode)
        width = 3 if name in ('position', 'velocity') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name == 'fixed' else nl.float32)
    emit(cx, starts, ends)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, velocity, damping, heat_capacity, temperature, dt, fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, velocity, damping, heat_capacity, temperature, dt, fixed)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)], (np.float32,) * 6 + (np.int32,))


def run(position, velocity, edges, damping, heat_capacity, temperature, dt, fixed=False):
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    if velocity.shape != position.shape or velocity.dtype != position.dtype:
        raise ValueError('expected matching position and velocity')
    shape = position.shape[:2]
    nenv, nnode = shape
    kernel = build(nnode, edges)
    fixed = np.broadcast_to(fixed, shape)
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    damping = np.broadcast_to(np.asarray(damping, np.float32), shape)
    temperature = np.broadcast_to(np.asarray(temperature, np.float32), shape)
    capacity = np.broadcast_to(np.asarray(heat_capacity, np.float32), (nenv, len(edges)))
    dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv, 1))
    if not all(np.isfinite(value).all() for value in (damping, temperature, capacity, dt)):
        raise ValueError('expected finite material data, temperature and timestep')
    if any(value <= 0 for value in capacity.flat) or any(value < 0 for data in (damping, dt) for value in data.flat):
        raise ValueError('expected positive heat capacity and nonnegative damping and dt')
    if not len(edges):
        capacity = np.ones((nenv, 1), np.float32)
    data = _CableData(nenv, position.dtype, position, velocity, damping, capacity, temperature, dt, fixed,
                      np.empty(shape, bool), *(np.empty(shape, np.float32) for _ in range(2)),
                      *(np.empty_like(position) for _ in range(5)), *(np.empty(shape, np.float32) for _ in range(4)),
                      np.empty(nenv, np.float32), np.empty(nenv, np.float32))
    result = kernel.simulate(data)
    return CableBendingHeat(*(getattr(result, name) for name in BINDING.writes))
