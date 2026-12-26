"""Soft cable stops with device-side endpoint selection and contact history."""

from math import isfinite
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.cable.supports.cable_sliding_mass.kernel import _clip, _locate, _scale
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.cable.supports.cable_slider_stop.static import BINDING
from neuron_sim.types import make_data_class


class CableSliderStop(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    arc_length: np.ndarray
    slider_velocity: np.ndarray
    compression: np.ndarray
    closing_speed: np.ndarray
    force: np.ndarray
    slider_force: np.ndarray
    node_force: np.ndarray
    support_reaction: np.ndarray
    dissipation: np.ndarray
    history: np.ndarray
    released: np.ndarray


_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _geometry(cx, position, one):
    count = position.shape[0] - 1
    tangent = cx.binary('sub', position.rows(1, count), position.rows(0, count))
    undo = _rescale(cx, tangent)
    length, valid = _normalize(cx, tangent, 0.)
    cx.issue('mul', length, length, undo)
    prefix = [cx.binary('fill', one, 0.)]
    for index in range(count):
        step = cx.binary('mul_rows', one, length.rows(index, 1))
        prefix.append(cx.binary('add', prefix[-1], step))
        cx.release(step)
    cx.release(undo)
    return length, valid, tangent, prefix


def _endpoint(cx, edges, side, one):
    inward = cx.temp(one.shape[0], 3)
    cx.issue('fill', inward, inward, 0.)
    for _, valid, _, tangent in (edges if side else reversed(edges)):
        for axis in range(3):
            component = cx.binary('mul_rows', one, tangent.cols(axis))
            cx.issue('copy_if', inward.cols(axis), component, valid)
            cx.release(component)
    if side:
        cx.issue('neg', inward, inward)
    return inward


def _compression(cx, travel, total, arc, side, zero):
    distance = cx.binary('sub', total, arc) if side else arc
    gap = cx.binary('sub', travel.cols(side), distance)
    active = cx.binary('greater', gap, zero)
    nonempty = cx.binary('greater', total, zero)
    cx.issue('mul', active, active, nonempty)
    return gap, active


def _contacts(cx, edges, total, arc, transport, dt, one, zero):
    fields = cx.fields
    for name in ('compression', 'closing_speed', 'force', 'dissipation'):
        fields[name] = cx.temp(arc.shape[0], 2)
    loads = cx.binary('fill', transport, 0.)
    pairs = []
    contacts = []
    for side, node in enumerate((0, transport.shape[0] - 1)):
        inward = _endpoint(cx, edges, side, one)
        relative = cx.temp(*inward.shape)
        for axis in range(3):
            cx.issue('mul_rows', relative.cols(axis), one, transport.rows(node, 1).cols(axis))
        cx.issue('sub', relative, relative, fields['slider_velocity'])
        closing = emit_dot3(cx, relative, inward)
        gap, active = _compression(cx, fields['travel'], total, arc, side, zero)
        contacts.append(active)
        compression = cx.select(active, gap, zero)
        spring = cx.binary('mul', compression, fields['stiffness'].cols(side))
        damping = cx.binary('mul', closing, fields['damping'].cols(side))
        lower = cx.binary('neg', spring)
        cx.issue('copy_if', damping, lower, cx.binary('greater', lower, damping))
        damper = cx.select(active, damping, zero)
        force = cx.binary('add', spring, damper)
        work = cx.binary('mul', dt, damper)
        cx.issue('mul', work, work, closing)
        for name, value in (('compression', compression), ('closing_speed', closing),
                            ('force', force), ('dissipation', work)):
            cx.issue('copy', fields[name].cols(side), value)
        pair = _scale(cx, inward, force)
        pairs.append(pair)
        target = loads.rows(node, 1)
        for index in range(arc.shape[0]):
            cx.issue('sub', target, target, pair.rows(index, 1))
    fields.update(node_force=loads, slider_force=cx.binary('add', *pairs))
    return contacts


def _advance(cx, free, dt):
    fields = cx.fields
    position, velocity = fields['position'], fields['velocity']
    force = fields['node_force']
    reaction = cx.binary('neg', force)
    zero = cx.binary('fill', free, 0.)
    step = cx.binary('mul_rows', free, fields['dt'])
    stationary = cx.binary('le', step, 0.)
    acceleration = _scale(cx, force, fields['inv_mass'])
    trial = cx.binary('add', velocity, _scale(cx, acceleration, step))
    target = cx.binary('add', position, _scale(cx, trial, step))
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), zero, free)
        cx.issue('copy_if', trial.cols(axis), velocity.cols(axis), stationary)
        cx.issue('copy_if', target.cols(axis), position.cols(axis), stationary)
    inverse = emit_recip(cx, fields['mass'])
    delta = _scale(cx, _scale(cx, fields['slider_force'], dt), inverse)
    speed = cx.binary('add', fields['slider_velocity'], delta)
    fields.update(position=target, velocity=trial, slider_velocity=speed, support_reaction=reaction)
    return _scale(cx, trial, free)


def _commit(cx, edges, length, arc, total, motion, contacts, dt, one, zero):
    fields = cx.fields
    _, fraction, tangent, masks, collapsed = _locate(cx, edges, arc, total, one, zero)
    next_length, _, _, prefix = _geometry(cx, fields['position'], one)
    stretch = cx.binary('sub', next_length, length)
    shift = cx.binary('copy', zero)
    local = cx.binary('fill', tangent, 0.)
    for index, mask in enumerate(masks):
        change = cx.binary('mul_rows', fraction, stretch.rows(index, 1))
        offset = cx.binary('sub', prefix[index], edges[index][0])
        cx.issue('add', change, change, offset)
        cx.issue('copy_if', shift, change, mask)
        start = motion.rows(index, 1)
        diff = cx.binary('sub', motion.rows(index + 1, 1), start)
        for axis in range(3):
            cx.issue('mul_rows', change, fraction, diff.cols(axis))
            cx.issue('mul_rows', offset, one, start.cols(axis))
            cx.issue('add', change, change, offset)
            cx.issue('copy_if', local.cols(axis), change, mask)
        for tile in (change, offset, diff):
            cx.release(tile)
    slip = emit_dot3(cx, cx.binary('sub', fields['slider_velocity'], local), tangent)
    target = cx.binary('add', arc, shift)
    cx.issue('add', target, target, cx.binary('mul', dt, slip))
    end = _clip(cx, target, prefix[-1], zero)
    cx.issue('copy_if', end, zero, collapsed)
    history = cx.binary('fill', fields['history'], 0.)
    released = cx.temp(*history.shape, nl.int32)
    for side, active in enumerate(contacts):
        _, retained = _compression(cx, fields['travel'], prefix[-1], end, side, zero)
        kept = cx.binary('mul', active, retained)
        cumulative = cx.binary('add', fields['history'].cols(side), fields['dissipation'].cols(side))
        cx.issue('copy_if', history.cols(side), cumulative, kept)
        cx.issue('greater', released.cols(side), active, retained)
    fields.update(arc_length=end, history=history, released=released)


def emit(cx):
    resident = set(range(len(cx.shapes))) - cx.free
    fields = cx.fields
    one = cx.binary('fill', fields['arc_length'], 1.)
    zero = cx.binary('fill', one, 0.)
    dt = cx.binary('mul_rows', one, fields['dt'])
    length, valid, tangent, prefix = _geometry(cx, fields['position'], one)
    inverse = emit_recip_or(cx, length, valid, 0.)
    edges = [(start, cx.binary('mul_rows', one, valid.rows(index, 1)),
              inverse.rows(index, 1), tangent.rows(index, 1)) for index, start in enumerate(prefix[:-1])]
    arc = _clip(cx, fields['arc_length'], prefix[-1], zero)
    free = cx.binary('lt', fields['fixed'], 1.)
    cx.issue('mul', free, free, cx.binary('greater', fields['inv_mass'], cx.binary('fill', free, 0.)))
    transport = _scale(cx, fields['velocity'], free)
    contacts = _contacts(cx, edges, prefix[-1], arc, transport, dt, one, zero)
    motion = _advance(cx, free, dt)
    _commit(cx, edges, length, arc, prefix[-1], motion, contacts, dt, one, zero)
    resident.update(tile.slot for tile in fields.values())
    for slot in set(range(len(cx.shapes))) - cx.free - resident:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def build(nnode, nslider, G=1):
    if type(nnode) is not int or nnode < 2 or type(nslider) is not int or nslider < 1:
        raise ValueError('expected at least two nodes and one slider')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = nnode if name in ('position', 'velocity', 'inv_mass', 'fixed') else nslider
        width = 3 if name in ('position', 'velocity', 'slider_velocity') else 1
        if name in ('travel', 'stiffness', 'damping', 'history'):
            width = 2
        cx.fields[name] = cx.temp(1 if name == 'dt' else rows, width, nl.int32 if name == 'fixed' else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, velocity, arc, speed, mass, inv_mass, travel, stiffness, damping, dt, history, fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, velocity, arc, speed, mass, inv_mass, travel, stiffness, damping, dt, history, fixed)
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
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)], (np.float32,) * 11 + (np.int32,))


def _pack(position, velocity, arc_length, slider_velocity, mass, inv_mass, travel, stiffness, damping,
          dt, history=0, fixed=False):
    if position.ndim != 3 or position.shape[1] < 2 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, nnode, 3) states with at least two nodes')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise ValueError('expected float32 states')
    shape = np.shape(arc_length)
    if len(shape) != 2 or shape[0] != len(position):
        raise ValueError('expected arc_length of shape (nenv, nslider)')

    def parameter(value, target):
        array = np.broadcast_to(np.asarray(value, np.float32), target)
        if not all(isfinite(item) for item in array.flat):
            raise ValueError('expected finite inputs')
        return array

    position, velocity = (parameter(value, position.shape) for value in (position, velocity))
    arc, mass = (parameter(value, shape) for value in (arc_length, mass))
    speed = parameter(slider_velocity, (*shape, 3))
    inv_mass = parameter(inv_mass, position.shape[:2])
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    dt = parameter(dt, (len(position),))
    travel, stiffness, damping, history = (parameter(value, (*shape, 2))
                                          for value in (travel, stiffness, damping, history))
    nonnegative = (inv_mass, travel, stiffness, damping, dt, history)
    if any(item <= 0 for item in mass.flat) or any(item < 0 for value in nonnegative for item in value.flat):
        raise ValueError('expected positive masses and nonnegative parameters')
    return _Data(len(arc), position.dtype, position, velocity, arc, speed, mass, inv_mass, travel, stiffness,
                 damping, dt, history, fixed, np.empty_like(travel), np.empty_like(travel), np.empty_like(travel),
                 np.empty_like(speed), np.empty_like(position), np.empty_like(position), np.empty_like(travel),
                 np.empty_like(travel, dtype=bool))


def run(position, velocity, arc_length, slider_velocity, mass, inv_mass, travel, stiffness, damping,
        dt, history=0, fixed=False) -> CableSliderStop:
    data = _pack(position, velocity, arc_length, slider_velocity, mass, inv_mass, travel, stiffness, damping,
                 dt, history, fixed)
    result = build(position.shape[1], data.arc_length.shape[1]).simulate(data)
    return CableSliderStop(*(getattr(result, name) for name in BINDING.writes))
