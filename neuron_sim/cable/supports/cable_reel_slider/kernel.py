"""Reeled cable: material lookup, spatial travel and two-sided impulse transfer."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize
from neuron_sim.cable.supports.cable_sliding_mass.kernel import _clip, _scale, _weight
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.cable.supports.cable_reel_slider.static import BINDING
from neuron_sim.types import make_data_class

CableReelSlider = namedtuple('CableReelSlider', BINDING.writes)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_NODES = ('material', 'position', 'velocity', 'fixed', 'node_impulse', 'fixed_impulse')
_BATCH = ('length', 'reel_speed', 'dt', 'actual_change')
_VECTORS = ('position', 'velocity', 'external_force', 'slider_velocity', 'slider_position',
            'node_impulse', 'fixed_impulse', 'support_impulse', 'cable_velocity')
_FLAGS = ('fixed', 'active', 'released', 'stopped')


def _shape(name, nodes, sliders):
    return (nodes if name in _NODES else 1 if name in _BATCH else sliders, 3 if name in _VECTORS else 1)


def _sample(cx, values, weights):
    result = cx.temp(weights[0].shape[0], values.shape[1])
    term = cx.temp(*weights[0].shape)
    for index, weight in enumerate(weights):
        for axis in range(values.shape[1]):
            dst = result.cols(axis)
            cx.issue('mul_rows', term if index else dst, weight, values.rows(index, 1).cols(axis))
            if index:
                cx.issue('add', dst, dst, term)
    cx.release(term)
    return result


def _differences(cx, starts):
    return [cx.binary('sub', left, right) for left, right in zip(starts, starts[1:], strict=False)] + [starts[-1]]


def _segment(cx, masks):
    result = cx.temp(*masks[0].shape, nl.int32)
    label = cx.temp(*masks[0].shape, nl.int32)
    cx.issue('fill', result, result, -1)
    for index, mask in enumerate(masks):
        cx.issue('fill', label, label, index)
        cx.issue('copy_if', result, label, mask)
    cx.release(label)
    return result


def _ratio(cx, numerator, denominator, valid):
    safe = cx.select(valid, denominator, 1.)
    inverse = emit_recip(cx, safe, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    return cx.select(valid, cx.binary('mul', numerator, inverse), 0.)


def _commit(cx, before, after, pickup, turn):
    fields = cx.fields
    impulse = cx.temp(*fields['position'].shape)
    cx.issue('fill', impulse, impulse, 0.)
    for weights, load in ((before, pickup), (after, turn)):
        for index, weight in enumerate(weights):
            contribution = _scale(cx, load, weight)
            node = impulse.rows(index, 1)
            for slider in range(weight.shape[0]):
                cx.issue('add', node, node, contribution.rows(slider, 1))
            cx.release(contribution)
    for name, mask in (('node_impulse', cx.binary('lt', fields['fixed'], 1)), ('fixed_impulse', fields['fixed'])):
        fields[name] = cx.binary('fill', impulse, 0.)
        for axis in range(3):
            cx.issue('copy_if', fields[name].cols(axis), impulse.cols(axis), mask)


def emit(cx):
    fields = cx.fields
    marks = fields['material']
    length, dt = fields['length'], fields['dt']
    count = marks.shape[0] - 1
    op = cx.binary
    low, high = marks.rows(0, 1), marks.rows(count, 1)
    capacity = op('sub', high, low)
    available = _clip(cx, op('add', length, op('mul', fields['reel_speed'], dt)), capacity, op('fill', dt, 0.))
    fields.update(length=available, actual_change=op('sub', available, length))
    if 'arc_length' not in fields:
        for name in ('node_impulse', 'fixed_impulse'):
            fields[name] = cx.temp(count + 1, 3)
            cx.issue('fill', fields[name], fields[name], 0.)
        return
    position, arc, mass = fields['position'], fields['arc_length'], fields['mass']
    one = op('fill', arc, 1.)
    zero = op('fill', arc, 0.)

    def expand(value):
        return op('mul_rows', one, value)

    def complement(mask):
        return op('sub', one, mask)

    def weights(masks, ratio):
        left = complement(ratio)
        return [_weight(cx, masks, index, ratio, left) for index in range(count + 1)]

    def cut(size):
        return cx.select(op('greater', capacity, size), op('add', low, size), high)

    end = cut(available)
    upper, lower = expand(end), expand(low)
    active = op('mul', complement(op('greater', arc, upper)), op('greater', upper, lower))
    previously_wound = cx.select(expand(op('le', length, 0.)), one, op('greater', arc, expand(cut(length))))
    released = op('mul', active, previously_wound)
    grid = [low]
    for index in range(1, count + 1):
        mark = marks.rows(index, 1)
        grid.append(cx.select(op('greater', mark, end), end, mark))
    spans = cx.temp(count, 1)
    for index in range(count):
        cx.issue('sub', spans.rows(index, 1), grid[index + 1], grid[index])
    valid = op('greater', spans, op('fill', spans, 0.))
    tangent = _scale(cx, op('sub', position.rows(1, count), position.rows(0, count)), valid)
    distance, nonzero = _normalize(cx, tangent, 0.)
    prefix = cx.temp(count + 1, 1)
    cx.issue('fill', prefix, prefix, 0.)
    # The running sum lives in a tile of its own and is copied into each prefix row. Adding row i of prefix into
    # row i + 1 of the same tile read a stale row on the chip (prefix rows 3 and 4 of the 'cross' case came out
    # 1 and 2 instead of 3 and 4) while the simulator gave the right sums.
    running = cx.temp(1, 1)
    cx.issue('fill', running, running, 0.)
    starts, exposed = [], []
    for index in range(count):
        cx.issue('add', running, running, distance.rows(index, 1))
        cx.issue('copy', prefix.rows(index + 1, 1), running)
        exposed.append(expand(valid.rows(index, 1)))
        reached = complement(op('greater', expand(grid[index]), arc))
        starts.append(op('mul', active, op('mul', exposed[-1], reached)))
    entry = _differences(cx, starts)
    last = _differences(cx, exposed)
    width = _sample(cx, spans, entry)
    offset = op('sub', arc, _sample(cx, marks, entry))
    fraction = _ratio(cx, offset, width, active)
    cx.issue('copy_if', fraction, one, op('mul', active, complement(op('greater', upper, arc))))
    before = weights(entry, fraction)
    transport = _scale(cx, fields['velocity'], op('lt', fields['fixed'], 1))
    cable = _sample(cx, transport, before)
    direction = _sample(cx, tangent, entry)
    sliding = op('mul', complement(released), _sample(cx, nonzero, entry))
    speed = op('mul', sliding, fields['relative_speed'])
    force = fields['external_force']
    axial = op('mul_rows', emit_dot3(cx, direction, force), dt)
    trial = op('add', speed, _ratio(cx, axial, mass, one))
    start = op('add', _sample(cx, prefix, entry), op('mul', fraction, _sample(cx, distance, entry)))
    target = op('add', start, op('mul_rows', trial, dt))
    forward, reverse = op('greater', trial, zero), op('lt', trial, 0.)
    brake_low = op('mul', reverse, op('le', target, 0.))
    total = expand(prefix.rows(count, 1))
    brake_high = op('mul', forward, complement(op('greater', total, target)))
    moving = op('sub', op('add', forward, reverse), op('add', brake_low, brake_high))
    reached = [complement(op('greater', expand(prefix.rows(index, 1)), target)) for index in range(count)]
    travel = _differences(cx, reached)
    local = _ratio(cx, op('sub', target, _sample(cx, prefix, travel)), _sample(cx, distance, travel), moving)
    moved = op('add', _sample(cx, marks, travel), op('mul', local, _sample(cx, spans, travel)))
    address = cx.select(moving, moved, arc)
    cx.issue('copy_if', brake_low, reverse, complement(op('greater', address, lower)))
    cx.issue('copy_if', brake_high, forward, complement(op('greater', upper, address)))
    stopped = op('add', brake_low, brake_high)
    cx.issue('copy_if', address, lower, brake_low)
    cx.issue('copy_if', address, upper, brake_high)
    ratio = cx.select(moving, local, fraction)
    cx.issue('copy_if', ratio, forward, stopped)
    exit_masks = []
    for index in range(count):
        mask = cx.select(moving, travel[index], entry[index])
        cx.issue('copy_if', mask, last[index], brake_high)
        cx.issue('copy_if', mask, one if index == 0 else zero, brake_low)
        exit_masks.append(mask)
    after = weights(exit_masks, ratio)
    exit_direction = _sample(cx, tangent, exit_masks)
    exit_cable = _sample(cx, transport, after)
    tip = [complement(exposed[0]), *last]
    point_weights = [cx.select(active, weight, parked) for weight, parked in zip(after, tip, strict=True)]
    point = _sample(cx, position, point_weights)
    rate = cx.select(stopped, zero, trial)
    world = fields['slider_velocity']
    next_world = op('add', exit_cable, _scale(cx, exit_direction, rate))
    applied = _scale(cx, force, expand(dt))
    pickup = _scale(cx, op('sub', op('sub', world, cable), _scale(cx, direction, speed)), mass)
    parked_load = op('add', _scale(cx, world, mass), applied)
    support = op('add', _scale(cx, parked_load, complement(active)), _scale(cx, pickup, released))
    brake = _scale(cx, exit_direction, op('mul', mass, op('mul', stopped, trial)))
    normal = op('sub', applied, _scale(cx, direction, emit_dot3(cx, applied, direction)))
    entry_load = _scale(cx, op('add', normal, _scale(cx, pickup, complement(released))), active)
    bend = _scale(cx, op('sub', direction, exit_direction), trial)
    turn = _scale(cx, op('add', op('sub', cable, exit_cable), bend), mass)
    _commit(cx, before, after, entry_load, turn)
    fields.update(segment=_segment(cx, entry), fraction=fraction, cable_velocity=cable, arc_length=address,
                  relative_speed=rate, next_segment=_segment(cx, exit_masks), next_fraction=ratio,
                  slider_position=point, slider_velocity=next_world, support_impulse=op('add', support, brake))
    for name, mask in (('active', active), ('released', released), ('stopped', stopped)):
        fields[name] = cx.temp(*mask.shape, nl.int32)
        cx.issue('copy', fields[name], mask)


def build(nnode, nslider, G=1):
    if type(nnode) is not int or type(nslider) is not int or nnode < 2 or nslider < 0:
        raise ValueError('expected at least two nodes and a nonnegative slider count')
    cx = _conv.Context(G)
    reads = BINDING.reads if nslider else ('material', 'length', 'reel_speed', 'dt')
    writes = BINDING.writes if nslider else ('length', 'actual_change', 'node_impulse', 'fixed_impulse')
    for name in reads:
        cx.fields[name] = cx.temp(*_shape(name, nnode, nslider), nl.int32 if name == 'fixed' else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(outputs)

    def launch(inputs):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(material, position, velocity, length, reel_speed, arc, speed, world, mass, force, dt, fixed):
        return launch((material, position, velocity, length, reel_speed, arc, speed, world, mass, force, dt, fixed))

    @nki.jit
    def unloaded(material, length, reel_speed, dt):
        return launch((material, length, reel_speed, dt))

    types = tuple(np.int32 if name == 'fixed' else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if nslider else unloaded, shapes[:len(reads)], types, reads, writes)


def _pack(material, position, velocity, length, reel_speed, arc_length, relative_speed,
          slider_velocity, mass, external_force, dt, fixed=False):
    if position.ndim != 3 or position.shape[-1] != 3 or position.shape[1] < 2 or velocity.shape != position.shape:
        raise ValueError('expected matching (env, node, 3) states')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise ValueError('expected float32 node states')
    batch, nodes = position.shape[:2]
    if np.ndim(arc_length) != 2 or len(arc_length) != batch or np.asarray(fixed).dtype != np.bool_:
        raise ValueError('expected (env, slider) addresses and boolean fixed')
    sliders = np.shape(arc_length)[1]
    values = locals()
    arrays = {}
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        rows, width = _shape(name, nodes, sliders)
        shape = (batch,) if name in _BATCH else (batch, rows, width) if width == 3 else (batch, rows)
        dtype = bool if name in _FLAGS else np.int32 if name in ('segment', 'next_segment') else np.float32
        if name in BINDING.reads:
            arrays[name] = np.broadcast_to(np.asarray(values[name], dtype), shape)
            if not np.isfinite(arrays[name]).all():
                raise ValueError('expected finite input')
        else:
            arrays[name] = np.empty(shape, dtype)
    marks = arrays['material']
    if not (arrays['mass'] > 0).all() or not (arrays['dt'] > 0).all():
        raise ValueError('expected positive mass and dt')
    size = arrays['length']
    if not ((marks[:, 1:] > marks[:, :-1]).all() and (size >= 0).all() and (size <= marks[:, -1] - marks[:, 0]).all()):
        raise ValueError('invalid material grid or length')
    if not (arrays['arc_length'] >= marks[:, :1]).all() or not (arrays['arc_length'] <= marks[:, -1:]).all():
        raise ValueError('slider outside material grid')
    return _Data(batch, position.dtype, **arrays)


def run(material, position, velocity, length, reel_speed, arc_length, relative_speed,
        slider_velocity, mass, external_force, dt, fixed=False) -> CableReelSlider:
    data = _pack(material, position, velocity, length, reel_speed, arc_length, relative_speed,
                 slider_velocity, mass, external_force, dt, fixed)
    data = build(position.shape[1], data.arc_length.shape[1]).simulate(data)
    return CableReelSlider(*(getattr(data, name) for name in BINDING.writes))
