"""Ordered rigid slider projection and material transport on resident NKI tiles."""

from collections import namedtuple
from math import isfinite

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.coupling.cable_rigid.cable_rigid_slider.static import BINDING
from neuron_sim.types import make_data_class

SliderStep = namedtuple('SliderStep', BINDING.writes)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_INT = ('fixed', 'active', 'body_id', 'segment', 'next_segment', 'stopped')


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _masked(cx, mask, vector):
    result = cx.binary('fill', vector, 0.)
    for col in range(vector.shape[1]):
        cx.issue('copy_if', result.cols(col), vector.cols(col), mask)
    return result


def _gather(cx, masks, rows):
    result = cx.binary('fill', rows[0], 0.)
    for mask, row in zip(masks, rows, strict=True):
        for col in range(row.shape[1]):
            cx.issue('copy_if', result.cols(col), row.cols(col), mask)
    return result


def _geometry(cx, zero):
    position = cx.fields['position']
    count = position.shape[0] - 1
    delta = cx.binary('sub', position.rows(1, count), position.rows(0, count))
    square = _math.emit_dot3(cx, delta, delta)
    safe = cx.select(cx.binary('le', square, 0.), cx.binary('fill', square, 1.), square)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, tile: ctx.binary('rsqrt_exact', tile), steps=0)
    lengths = cx.binary('mul', square, inverse)
    tangent = _math._scale(cx, inverse, delta)
    material, distance = [zero], [zero]
    for index in range(count):
        rest = cx.fields['rest_length'].rows(index, 1)
        length = cx.select(cx.binary('greater', rest, zero), lengths.rows(index, 1), 0.)
        material.append(cx.binary('add', material[-1], rest))
        distance.append(cx.binary('add', distance[-1], length))
    return material, distance, tangent, lengths


def _locate(cx, bounds, target, enabled, zero):
    """Last nonempty span whose start is at or before the clipped target."""
    remaining = enabled
    masks = []
    label = cx.binary('fill', zero, -1.)
    start, width = cx.binary('copy', zero), cx.binary('fill', zero, 1.)
    for index in reversed(range(len(bounds) - 1)):
        base, end = bounds[index:index + 2]
        candidate = cx.binary('greater', end, base)
        cx.issue('copy_if', candidate, zero, cx.binary('greater', base, target))
        mask = cx.binary('mul', remaining, candidate)
        masks.append(mask)
        remaining = cx.binary('sub', remaining, mask)
        cx.issue('copy_if', label, cx.binary('fill', zero, float(index)), mask)
        cx.issue('copy_if', start, base, mask)
        cx.issue('copy_if', width, cx.binary('sub', end, base), mask)
    offset = cx.binary('sub', target, start)
    ratio = cx.binary('mul', offset, _inverse(cx, width))
    cx.issue('copy_if', ratio, cx.binary('fill', zero, 1.), cx.binary('le', cx.binary('sub', width, offset), 0.))
    return masks[::-1], label, cx.select(enabled, ratio, 0.)


def _clip(cx, value, limit):
    result = cx.select(cx.binary('greater', value, limit), limit, value)
    return cx.select(cx.binary('lt', value, 0.), cx.binary('fill', value, 0.), result)


def _project(cx, tangent, relative, arm, inertia, diagonal, responsive):
    """A-orthogonalize the transverse basis, then the stop direction."""
    absolute = cx.binary('abs', tangent)
    minimum = cx.temp(1, 1)
    cx.issue('min_cols', minimum, absolute)
    axis = cx.binary('fill', tangent, 0.)
    remaining = responsive
    for col in range(3):
        larger = cx.binary('greater', absolute.cols(col), minimum)
        rest = cx.binary('mul', remaining, larger)
        cx.issue('sub', axis.cols(col), remaining, rest)
        remaining = rest
    normal = _math.emit_cross(cx, tangent, axis)
    basis = []
    residual = relative
    applied = cx.binary('fill', relative, 0.)
    for direction in (normal, _math.emit_cross(cx, tangent, normal), tangent):
        for previous, response, inverse in basis:
            factor = cx.binary('mul', _math.emit_dot3(cx, response, direction), inverse)
            direction = cx.binary('sub', direction, _math._scale(cx, factor, previous))
        spin = _math.emit_mat_vec(cx, inertia, _math.emit_cross(cx, arm, direction))
        response = _math.emit_scale_add(cx, _math.emit_cross(cx, spin, arm), diagonal, direction)
        pivot = _math.emit_dot3(cx, direction, response)
        inverse = _inverse(cx, cx.select(responsive, pivot, 1.))
        basis.append((direction, response, inverse))
        if len(basis) == 3:
            slip = cx.select(responsive, _math.emit_dot3(cx, tangent, residual), 0.)
            brake = _math._scale(cx, cx.binary('mul', slip, inverse), direction)
            return applied, slip, brake
        factor = cx.binary('mul', _math.emit_dot3(cx, direction, relative), inverse)
        applied = cx.binary('sub', applied, _math._scale(cx, factor, direction))
        residual = cx.binary('sub', residual, _math._scale(cx, factor, response))


def _slot(cx, slot, geometry, mobility, zero):
    fields = cx.fields
    material, distance, tangents, lengths = geometry
    op = cx.binary

    def port(name):
        return fields[name].rows(slot, 1)

    def put(name, value):
        cx.issue('copy', port(name), value)

    def gather(name, masks):
        return _gather(cx, masks, [fields[name].rows(index, 1) for index in range(len(masks))])

    owner = op('copy', port('body_id'))
    bodies = [op('le', op('abs', op('offset', owner, -float(index))), 0.)
              for index in range(fields['xpos'].shape[0])]
    enabled = op('mul', op('ge', owner, 0.), op('copy', port('active')))
    enabled = op('mul', enabled, op('greater', fields['dt'], zero))
    enabled = op('mul', enabled, op('greater', distance[-1], zero))
    arc = port('arc_length')
    cx.issue('copy_if', arc, _clip(cx, arc, material[-1]), enabled)
    entry, label, fraction = _locate(cx, material, arc, enabled, zero)
    length = _gather(cx, entry, [lengths.rows(index, 1) for index in range(len(entry))])
    valid = op('greater', length, zero)
    put('segment', cx.select(valid, label, -1.))
    fraction = cx.select(valid, fraction, 0.)
    put('fraction', fraction)
    left = op('sub', valid, fraction)
    weights = [op('add', op('mul', before, fraction), op('mul', after, left))
               for before, after in zip([zero, *entry], [*entry, zero], strict=True)]
    point = op('fill', port('point'), 0.)
    wire = op('fill', point, 0.)
    diagonal = op('copy', zero)
    for index, weight in enumerate(weights):
        point = _math.emit_scale_add(cx, point, weight, fields['position'].rows(index, 1))
        wire = _math.emit_scale_add(cx, wire, weight, fields['velocity'].rows(index, 1))
        diagonal = op('add', diagonal, op('mul', op('mul', weight, weight), mobility.rows(index, 1)))
    put('point', point)
    arm = _math.emit_rotate(cx, port('anchor'), gather('xquat', bodies))
    put('anchor_position', _masked(cx, valid, op('add', gather('xpos', bodies), arm)))
    rotation = _math.emit_cross(cx, gather('omega', bodies), arm)
    relative = _masked(cx, valid, op('sub', op('add', gather('body_velocity', bodies), rotation), wire))
    put('relative_velocity', relative)
    mass = gather('body_inv_mass', bodies)
    inertia = _masked(cx, op('greater', mass, zero), gather('inv_inertia', bodies))
    diagonal = op('add', diagonal, mass)
    responsive = op('mul', valid, op('greater', diagonal, zero))
    tangent = _gather(cx, entry, [tangents.rows(index, 1) for index in range(len(entry))])
    applied, slip, brake = _project(cx, tangent, relative, arm, inertia, diagonal, responsive)
    start = op('add', _gather(cx, entry, distance[:-1]), op('mul', fraction, length))
    travel = op('add', start, op('mul', fields['dt'], slip))
    forward = op('greater', slip, zero)
    backward = op('lt', slip, 0.)
    moving = op('add', forward, backward)
    stopped = op('add', op('mul', backward, op('le', travel, 0.)),
                 op('mul', forward, op('le', op('sub', distance[-1], travel), 0.)))
    put('stopped', stopped)
    put('relative_speed', cx.select(stopped, zero, slip))
    target, next_label, ratio = _locate(cx, distance, _clip(cx, travel, distance[-1]), moving, zero)
    base = _gather(cx, target, material[:-1])
    span = op('sub', _gather(cx, target, material[1:]), base)
    cx.issue('copy_if', arc, op('add', base, op('mul', ratio, span)), moving)
    put('next_segment', cx.select(moving, next_label, cx.select(valid, label, -1.)))
    put('next_fraction', cx.select(moving, ratio, fraction))
    applied = op('sub', applied, _masked(cx, stopped, brake))
    put('impulse', applied)
    torque = _math.emit_cross(cx, arm, applied)

    def accumulate(name, index, delta, update=None):
        dest = fields[name].rows(index, 1)
        if update is None:
            cx.issue('add', dest, dest, delta)
        else:
            value = op('add', dest, delta)
            for col in range(3):
                cx.issue('copy_if', dest.cols(col), value.cols(col), update)

    for index, weight in enumerate(weights):
        load = _math._scale(cx, op('neg', weight), applied)
        accumulate('node_impulse', index, load)
        mobile = mobility.rows(index, 1)
        update = op('greater', op('mul', mobile, weight), zero)
        accumulate('velocity', index, _math._scale(cx, mobile, load), update)
    linear = _math._scale(cx, mass, applied)
    spin = _math.emit_mat_vec(cx, inertia, torque)
    for index, mask in enumerate(bodies):
        update = op('mul', mask, op('mul', valid, op('greater', mass, zero)))
        accumulate('body_impulse', index, applied, mask)
        accumulate('angular_impulse', index, torque, mask)
        accumulate('body_velocity', index, linear, update)
        accumulate('omega', index, spin, update)


def emit(cx):
    fields = cx.fields
    for name in ('node_impulse', 'body_impulse', 'angular_impulse'):
        cx.issue('fill', fields[name], fields[name], 0.)
    zero = cx.binary('fill', fields['dt'], 0.)
    geometry = _geometry(cx, zero)
    mobility = cx.select(cx.binary('le', fields['fixed'], 0.), fields['inv_mass'], 0.)
    resident = set(range(len(cx.shapes))) - cx.free
    for slot in range(fields['arc_length'].shape[0]):
        _slot(cx, slot, geometry, mobility, zero)
        for index in set(range(len(cx.shapes))) - resident - cx.free:
            cx.release(_conv.Tile(index, 0, cx.shapes[index][2], 0, cx.shapes[index][3]))
    for name, load, mass in (('reaction', 'node_impulse', mobility),
                             ('body_reaction', 'body_impulse', fields['body_inv_mass']),
                             ('angular_reaction', 'angular_impulse', fields['body_inv_mass'])):
        support = cx.binary('le', mass, 0.)
        cx.issue('copy', fields[name], _masked(cx, support, cx.binary('neg', fields[load])))


def _layout(nodes, bodies, slots):
    return dict(position=(nodes, 3), velocity=(nodes, 3), inv_mass=(nodes, 1), rest_length=(nodes - 1, 1),
                xpos=(bodies, 3), xquat=(bodies, 4), body_velocity=(bodies, 3), omega=(bodies, 3),
                body_inv_mass=(bodies, 1), inv_inertia=(bodies, 9), body_id=(slots, 1), anchor=(slots, 3),
                arc_length=(slots, 1), dt=(1, 1), fixed=(nodes, 1), active=(slots, 1), segment=(slots, 1),
                fraction=(slots, 1), next_segment=(slots, 1), next_fraction=(slots, 1), point=(slots, 3),
                anchor_position=(slots, 3), relative_velocity=(slots, 3), relative_speed=(slots, 1),
                stopped=(slots, 1), impulse=(slots, 3), node_impulse=(nodes, 3), body_impulse=(bodies, 3),
                angular_impulse=(bodies, 3), reaction=(nodes, 3), body_reaction=(bodies, 3),
                angular_reaction=(bodies, 3))


def build(nnode, nbody=None, nslot=None, G=1):
    if nbody is None and nslot is None:
        model = nnode
        return model.cache((__name__, G), lambda: build(model.nnode, model.nbody, model.nslot, G))
    if nnode < 2 or nbody < 1 or nslot < 1:
        raise ValueError('expected at least two nodes, one body and one slot')
    cx = _conv.Context(G)
    for name, shape in _layout(nnode, nbody, nslot).items():
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INT else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, velocity, inv_mass, rest_length, xpos, xquat, body_velocity, omega,
               body_inv_mass, inv_inertia, body_id, anchor, arc_length, dt, fixed, active):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, velocity, inv_mass, rest_length, xpos, xquat, body_velocity, omega,
                                        body_inv_mass, inv_inertia, body_id, anchor, arc_length, dt, fixed, active)):
            nisa.dma_copy(dst=tiles[index], src=source)
        _conv.execute_ops(tiles, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[index])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(dtypes)], dtypes)


def pack(position, velocity, inv_mass, rest_length, xpos, xquat, body_velocity, omega,
         body_inv_mass, inv_inertia, body_id, anchor, arc_length, dt, fixed=False, active=True):
    inputs = locals()
    count, nodes, width = position.shape
    bodies = xpos.shape[1]
    arc = np.asarray(arc_length, np.float32)
    if nodes < 2 or width != 3 or arc.ndim != 2 or len(arc) != count:
        raise ValueError('expected a chain and (env, slot) arc lengths')
    fields = {}
    for name, (rows, cols) in _layout(nodes, bodies, arc.shape[1]).items():
        shape = (count, rows, cols) if cols > 1 else (count, rows)
        if name == 'dt':
            shape = (count,)
        if name == 'inv_inertia':
            shape = (count, bodies, 3, 3)
        dtype = bool if name in ('active', 'fixed', 'stopped') else np.int32 if name in _INT else np.float32
        if name not in BINDING.reads:
            fields[name] = np.full(shape, -1 if name in ('segment', 'next_segment') else 0, dtype)
            continue
        value = np.asarray(inputs[name])
        if name in ('position', 'velocity', 'xpos', 'xquat', 'body_velocity', 'omega'):
            if value.dtype != np.float32 or value.shape != shape:
                raise TypeError('expected matching float32 states')
        if dtype is bool and value.dtype != bool:
            raise TypeError('expected boolean masks')
        if name == 'body_id' and (value.dtype.kind not in 'iu' or any(not -1 <= item < bodies for item in value.flat)):
            raise ValueError('expected body indices or -1')
        fields[name] = np.broadcast_to(value.astype(dtype, copy=False), shape)
        if name in ('inv_mass', 'body_inv_mass', 'dt', 'rest_length'):
            if any(not isfinite(item) or item < 0 for item in fields[name].flat):
                raise ValueError('expected finite nonnegative masses, time and lengths')
    return _Data(count, position.dtype, **fields)


def unpack(data):
    return SliderStep(*(getattr(data, name) for name in BINDING.writes))


def run(*args, **kwargs):
    data = pack(*args, **kwargs)
    if data.arc_length.size and data.xpos.shape[1]:
        data = build(data.position.shape[1], data.xpos.shape[1], data.arc_length.shape[1]).simulate(data)
    return unpack(data)
