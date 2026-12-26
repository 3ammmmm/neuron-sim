"""Independent sliding masses on a frozen cable, with device-side arc lookup."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding, make_data_class


class SlidingMass(NamedTuple):
    segment: np.ndarray
    fraction: np.ndarray
    cable_velocity: np.ndarray
    acceleration: np.ndarray
    arc_length: np.ndarray
    relative_speed: np.ndarray
    next_segment: np.ndarray
    next_fraction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    stopped: np.ndarray
    force_start: np.ndarray
    force_end: np.ndarray
    stop_force: np.ndarray
    node_force: np.ndarray


BINDING = Binding('cable_sliding_mass', ('node_position', 'node_velocity', 'arc_length', 'relative_speed',
                                        'mass', 'external_force', 'dt', 'fixed'), SlidingMass._fields)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _geometry(cx, position, one):
    count = position.shape[0] - 1
    tangent = cx.binary('sub', position.rows(1, count), position.rows(0, count))
    undo = _rescale(cx, tangent)
    length, valid = _normalize(cx, tangent, 0.)
    cx.issue('mul', length, length, undo)
    cx.release(undo)
    inverse = emit_recip_or(cx, length, valid, 0.)
    prefix = cx.binary('fill', one, 0.)
    edges = []
    for index in range(count):
        nonempty = cx.binary('mul_rows', one, valid.rows(index, 1))
        edges.append((prefix, nonempty, inverse.rows(index, 1), tangent.rows(index, 1)))
        step = cx.binary('mul_rows', one, length.rows(index, 1))
        prefix = cx.binary('add', prefix, step)
        cx.release(step)
    cx.release(length)
    cx.release(valid)
    return edges, prefix


def _clip(cx, value, upper, zero):
    low = cx.binary('lt', value, 0.)
    result = cx.select(low, zero, value)
    high = cx.binary('greater', result, upper)
    cx.issue('copy_if', result, upper, high)
    cx.release(low)
    cx.release(high)
    return result


def _locate(cx, edges, arc, total, one, zero):
    """Reverse priority: only the last nonempty start at or below arc wins."""
    segment = cx.temp(*arc.shape, nl.int32)
    cx.issue('fill', segment, segment, -1)
    direction = cx.temp(arc.shape[0], 3)
    cx.issue('fill', direction, direction, 0.)
    local = cx.binary('copy', zero)
    remaining = cx.binary('copy', one)
    masks = []
    label = cx.temp(*arc.shape, nl.int32)
    for index in reversed(range(len(edges))):
        start, valid, inverse, tangent = edges[index]
        offset = cx.binary('sub', arc, start)
        mask = cx.binary('ge', offset, 0.)
        cx.issue('mul', mask, mask, valid)
        cx.issue('mul', mask, mask, remaining)
        cx.issue('sub', remaining, remaining, mask)
        masks.append(mask)
        cx.issue('fill', label, label, index)
        cx.issue('copy_if', segment, label, mask)
        cx.issue('mul_rows', offset, offset, inverse)
        cx.issue('copy_if', local, offset, mask)
        for axis in range(3):
            cx.issue('mul_rows', offset, mask, tangent.cols(axis))
            cx.issue('add', direction.cols(axis), direction.cols(axis), offset)
        cx.release(offset)
    cx.release(label)
    masks.reverse()
    clipped = _clip(cx, local, one, zero)
    interior = cx.binary('greater', total, arc)
    fraction = cx.binary('sub', one, remaining)
    cx.issue('copy_if', fraction, clipped, interior)
    cx.release(interior)
    cx.release(clipped)
    cx.release(local)
    return segment, fraction, direction, masks, remaining


def _acceleration(cx, axial, mass):
    """Use the vector reciprocal because acceleration determines endpoint stops."""
    inverse = emit_recip(cx, mass, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    result = cx.binary('mul', axial, inverse)
    cx.release(inverse)
    return result


def _scale(cx, vector, factor):
    result = cx.temp(*vector.shape)
    for axis in range(3):
        cx.issue('mul', result.cols(axis), vector.cols(axis), factor)
    return result


def _weight(cx, masks, index, fraction, complement):
    weight = cx.binary('mul', masks[index - 1], fraction) if index else cx.binary('fill', fraction, 0.)
    if index < len(masks):
        right = cx.binary('mul', masks[index], complement)
        cx.issue('add', weight, weight, right)
        cx.release(right)
    return weight


def _nodes(cx, entry, exit_masks, normal, collapsed, one):
    fields = cx.fields
    position, velocity = fields['node_position'], fields['node_velocity']
    loads = cx.temp(*position.shape)
    cx.issue('fill', loads, loads, 0.)
    free = cx.binary('lt', fields['fixed'], 1.)
    transport = cx.temp(*velocity.shape)
    cx.issue('fill', transport, transport, 0.)
    for axis in range(3):
        cx.issue('copy_if', transport.cols(axis), velocity.cols(axis), free)
    cx.release(free)
    left = cx.binary('sub', one, fields['fraction'])
    next_left = cx.binary('sub', one, fields['next_fraction'])
    fields.update(force_start=_scale(cx, normal, left), force_end=_scale(cx, normal, fields['fraction']),
                  node_force=loads, position=cx.temp(*normal.shape), cable_velocity=cx.temp(*normal.shape))
    for name in ('position', 'cable_velocity'):
        cx.issue('fill', fields[name], fields[name], 0.)
    term = cx.temp(*one.shape)
    for index in range(position.shape[0]):
        before = _weight(cx, entry, index, fields['fraction'], left)
        after = _weight(cx, exit_masks, index, fields['next_fraction'], next_left)
        reaction = _scale(cx, normal, before)
        brake = _scale(cx, fields['stop_force'], after)
        cx.issue('add', reaction, reaction, brake)
        cx.release(brake)
        node = loads.rows(index, 1)
        for slider in range(normal.shape[0]):
            cx.issue('add', node, node, reaction.rows(slider, 1))
        cx.release(reaction)
        point_weight = cx.binary('add', after, collapsed) if index == 0 else after
        for name, source, weight in (('cable_velocity', transport, before), ('velocity', transport, after),
                                     ('position', position, point_weight)):
            for axis in range(3):
                dst = fields[name].cols(axis)
                cx.issue('mul_rows', term, weight, source.rows(index, 1).cols(axis))
                cx.issue('add', dst, dst, term)
        if index == 0:
            cx.release(point_weight)
        cx.release(before)
        cx.release(after)
    cx.release(term)
    cx.release(transport)
    cx.release(left)
    cx.release(next_left)


def _stop(cx, end, total, trial, mass, dt, zero):
    backward = cx.binary('lt', trial, 0.)
    forward = cx.binary('greater', trial, zero)
    cx.issue('copy_if', backward, zero, cx.binary('greater', end, zero))
    cx.issue('copy_if', forward, zero, cx.binary('greater', total, end))
    stop = cx.binary('add', backward, forward)
    cx.issue('copy_if', stop, zero, cx.binary('le', dt, 0.))
    stopped = cx.temp(*end.shape, nl.int32)
    cx.issue('greater', stopped, stop, zero)
    rate = cx.select(stop, zero, trial)
    impulse = cx.binary('mul', mass, trial)
    cx.issue('mul', impulse, impulse, emit_recip_or(cx, dt, stop, 0.))
    return stopped, rate, impulse


def emit(cx):
    resident = set(range(len(cx.shapes))) - cx.free
    fields = cx.fields
    arc, speed, mass, force, dt = (fields[name] for name in BINDING.reads[2:7])
    one = cx.binary('fill', arc, 1.)
    zero = cx.binary('fill', arc, 0.)
    edges, total = _geometry(cx, fields['node_position'], one)
    start = _clip(cx, arc, total, zero)
    segment, fraction, tangent, entry, collapsed = _locate(cx, edges, start, total, one, zero)
    axial = emit_dot3(cx, force, tangent)
    acceleration = _acceleration(cx, axial, mass)
    trial = cx.binary('mul', dt, acceleration)
    cx.issue('add', trial, speed, trial)
    cx.issue('copy_if', trial, zero, collapsed)
    target = cx.binary('mul', dt, trial)
    cx.issue('add', target, start, target)
    end = _clip(cx, target, total, zero)
    next_segment, next_fraction, direction, exit_masks, _ = _locate(cx, edges, end, total, one, zero)
    stopped, rate, impulse = _stop(cx, end, total, trial, mass, dt, zero)
    normal = _scale(cx, tangent, axial)
    cx.issue('sub', normal, force, normal)
    for axis in range(3):
        cx.issue('copy_if', normal.cols(axis), zero, collapsed)
    fields.update(segment=segment, fraction=fraction, acceleration=acceleration, arc_length=end, relative_speed=rate,
                  next_segment=next_segment, next_fraction=next_fraction, stopped=stopped,
                  velocity=_scale(cx, direction, rate), stop_force=_scale(cx, direction, impulse))
    node_inputs = (*entry, *exit_masks, normal, collapsed, one)
    resident.update(tile.slot for tile in (*fields.values(), *node_inputs))
    for slot in set(range(len(cx.shapes))) - cx.free - resident:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))
    _nodes(cx, entry, exit_masks, normal, collapsed, one)
    for tile in node_inputs:
        cx.release(tile)


def build(nnode, nmass, G=1):
    if type(nnode) is not int or nnode < 2 or type(nmass) is not int or nmass < 1:
        raise ValueError('expected at least two nodes and one mass')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = nnode if name in ('node_position', 'node_velocity', 'fixed') else nmass
        width = 3 if name in ('node_position', 'node_velocity', 'external_force') else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name == 'fixed' else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, velocity, arc, speed, mass, force, dt, fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, velocity, arc, speed, mass, force, dt, fixed)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)], (np.float32,) * 7 + (np.int32,))


def _pack(position, velocity, arc_length, relative_speed, mass, external_force, dt, fixed=False):
    if position.ndim != 3 or position.shape[-1] != 3 or position.shape[1] < 2 or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, nnode, 3) states with at least two nodes')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise ValueError('expected float32 states')
    arc = np.asarray(arc_length, np.float32)
    if arc.ndim != 2 or len(arc) != len(position):
        raise ValueError('expected arc_length of shape (nenv, nmass)')
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    speed, mass, dt = (np.broadcast_to(np.asarray(value, np.float32), arc.shape)
                       for value in (relative_speed, mass, dt))
    if any(not value > 0 for value in mass.flat) or any(not value >= 0 for value in dt.flat):
        raise ValueError('expected positive mass and nonnegative dt')
    force = np.broadcast_to(np.asarray(external_force, np.float32), (*arc.shape, 3))
    outputs = {}
    for name in BINDING.writes:
        if name in ('segment', 'next_segment'):
            outputs[name] = np.empty(arc.shape, np.int32)
        elif name in ('fraction', 'next_fraction', 'acceleration', 'stopped'):
            outputs[name] = np.empty(arc.shape, bool if name == 'stopped' else np.float32)
        elif name not in BINDING.reads:
            outputs[name] = np.zeros_like(position) if name == 'node_force' else np.empty_like(force)
    return _Data(len(arc), position.dtype, position, velocity, arc, speed, mass, force, dt, fixed, **outputs)


def run(position, velocity, arc_length, relative_speed, mass, external_force, dt, fixed=False) -> SlidingMass:
    data = _pack(position, velocity, arc_length, relative_speed, mass, external_force, dt, fixed)
    if data.arc_length.size:
        data = build(position.shape[1], data.arc_length.shape[1]).simulate(data)
    return SlidingMass(*(getattr(data, name) for name in BINDING.writes))
