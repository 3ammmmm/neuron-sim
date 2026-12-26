"""Joint backlash, bristle history and transmitted load update."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding

BINDING = Binding(
    'drive_reversal',
    ('offset', 'velocity', 'command', 'side', 'displacement', 'timestep', 'gap', 'stiffness',
     'static_friction', 'dynamic_friction', 'stribeck_velocity', 'viscous', 'actuator_moment', 'reset'),
    ('offset', 'side', 'displacement', 'friction_force', 'actuator_force', 'qfrc_actuator', 'dissipation'),
)


def _sign(cx, value):
    result = cx.binary('ge', value, 0.)
    nonpositive = cx.binary('le', value, 0.)
    cx.issue('sub', result, result, nonpositive)
    cx.release(nonpositive)
    return result


def _side(cx, end, gap, previous, direction, zero, bilateral):
    flank = _sign(cx, end)
    moving = cx.binary('abs', direction)
    candidate = cx.select(moving, direction, previous)
    cx.release(moving)
    aligned = cx.binary('mul', candidate, flank)
    cx.issue('greater', aligned, aligned, zero)
    side = cx.select(aligned, flank, 0.)
    cx.release(aligned)
    magnitude = cx.binary('abs', end)
    outside = cx.binary('greater', magnitude, gap)
    cx.issue('copy_if', side, flank, outside)
    cx.release(outside)
    cx.release(flank)
    inside = cx.binary('greater', gap, magnitude)
    cx.issue('copy_if', side, zero, inside)
    cx.release(inside)
    origin = cx.binary('le', magnitude, 0.)
    cx.release(magnitude)
    cx.issue('mul', origin, origin, bilateral)
    cx.issue('copy_if', side, candidate, origin)
    cx.release(origin)
    cx.release(candidate)
    return side


def _travel(cx, position, direction, gap, length, zero):
    travel = cx.binary('mul', direction, position)
    cx.issue('sub', travel, travel, gap)
    mask = cx.binary('greater', zero, travel)
    cx.issue('copy_if', travel, zero, mask)
    cx.issue('greater', mask, travel, length)
    cx.issue('copy_if', travel, length, mask)
    cx.release(mask)
    return travel


def _distance(cx, fields):
    ratio = emit_div(cx, fields['velocity'], fields['stribeck_velocity'])
    cx.issue('mul', ratio, ratio, ratio)
    cx.issue('neg', ratio, ratio)
    decay = emit_exp(cx, ratio)
    cx.release(ratio)
    dynamic = fields['dynamic_friction']
    limit = cx.binary('sub', fields['static_friction'], dynamic)
    cx.issue('mul', limit, limit, decay)
    cx.release(decay)
    cx.issue('add', limit, limit, dynamic)
    distance = emit_div(cx, limit, fields['stiffness'])
    cx.release(limit)
    return distance


def _decay(cx, extent):
    """Return exp(x), -expm1(x) using half-unit intervals for -4 <= x <= 0."""
    decay = emit_exp(cx, extent)
    local = cx.binary('ge', extent, -4.)
    remainder = cx.select(local, extent, 0.)
    factor = cx.binary('fill', extent, 1.)
    for shift, multiplier in ((2., 0.1353352832366127), (1., 0.3678794411714423), (0.5, 0.6065306597126334)):
        move = cx.binary('lt', remainder, -shift)
        shifted = cx.binary('offset', remainder, shift)
        cx.issue('copy_if', remainder, shifted, move)
        cx.issue('scale', shifted, factor, multiplier)
        cx.issue('copy_if', factor, shifted, move)
        cx.release(shifted)
        cx.release(move)
    series = cx.binary('scale', remainder, -1 / 40320)
    for coefficient in (-1 / 5040, -1 / 720, -1 / 120, -1 / 24, -1 / 6, -0.5, -1.):
        cx.issue('offset', series, series, coefficient)
        cx.issue('mul', series, series, remainder)
    cx.release(remainder)
    value = cx.binary('neg', series)
    cx.issue('offset', value, value, 1.)
    cx.issue('mul', value, value, factor)
    cx.issue('copy_if', decay, value, local)
    cx.release(value)
    cx.release(local)
    cx.release(factor)
    weight = cx.binary('offset', decay, -1.)
    cx.issue('neg', weight, weight)
    small = cx.binary('ge', extent, -0.5)
    cx.issue('copy_if', weight, series, small)
    cx.release(series)
    cx.release(small)
    return decay, weight


def _segment(cx, start, travel, target, distance, inverse, spring_direction, drag, *, commit):
    extent = cx.binary('mul', travel, inverse)
    cx.issue('neg', extent, extent)
    decay, weight = _decay(cx, extent)
    cx.release(extent)
    state = None
    if commit:
        state = cx.binary('mul', decay, start)
        approach = cx.binary('mul', weight, target)
        cx.issue('add', state, state, approach)
        cx.release(approach)
    cx.release(decay)
    work = cx.binary('sub', start, target)
    cx.issue('mul', work, work, distance)
    cx.issue('mul', work, work, weight)
    cx.release(weight)
    base = cx.binary('mul', target, travel)
    cx.issue('add', work, base, work)
    cx.issue('mul', work, spring_direction, work)
    cx.issue('mul', base, drag, travel)
    cx.issue('add', work, work, base)
    cx.release(base)
    return state, work


def _load(cx, moment, force):
    drives, dofs = moment.shape
    terms = cx.temp(drives, dofs)
    for column in range(dofs):
        cx.issue('mul', terms.cols(column), moment.cols(column), force)
    load = cx.binary('copy', terms.rows(0, 1))
    for drive in range(1, drives):
        cx.issue('add', load, load, terms.rows(drive, 1))
    cx.release(terms)
    return load


def emit(cx, fields):
    """Emit a full frame without modifying any resident input."""
    offset, velocity, gap = fields['offset'], fields['velocity'], fields['gap']
    stiffness = fields['stiffness']
    zero = cx.binary('fill', offset, 0.)
    keep = cx.binary('le', fields['reset'], 0.)
    previous = cx.binary('mul_rows', fields['side'], keep)
    direction = _sign(cx, velocity)
    length = cx.binary('mul_rows', velocity, fields['timestep'])
    end = cx.binary('add', offset, length)
    cx.issue('abs', length, length)
    bilateral = cx.binary('le', gap, 0.)
    side = _side(cx, end, gap, previous, direction, zero, bilateral)

    distance = _distance(cx, fields)
    active = cx.binary('greater', distance, zero)
    inverse = emit_recip_or(cx, distance, active, 1.)
    start = cx.binary('mul_rows', fields['displacement'], keep)
    cx.release(keep)
    cx.issue('mul', start, start, active)
    cx.release(active)
    cx.issue('mul', previous, previous, offset)
    unmatched = cx.binary('greater', gap, previous)
    cx.release(previous)
    cx.issue('copy_if', unmatched, zero, bilateral)
    cx.issue('copy_if', start, zero, unmatched)
    cx.release(unmatched)

    projection = cx.binary('mul', side, offset)
    broken = cx.binary('greater', gap, projection)
    cx.release(projection)
    cx.issue('copy_if', broken, zero, bilateral)
    reverse = cx.binary('neg', direction)
    departing = _travel(cx, offset, reverse, gap, length, zero)
    cx.release(reverse)
    cx.issue('mul', departing, departing, broken)
    arriving = _travel(cx, end, direction, gap, length, zero)
    cx.issue('copy_if', length, arriving, broken)
    cx.release(arriving)
    initial = cx.select(broken, zero, start)
    cx.release(broken)

    target = cx.binary('mul', direction, distance)
    spring_direction = cx.binary('mul', stiffness, direction)
    cx.release(direction)
    viscous = cx.binary('mul', fields['viscous'], velocity)
    drag = cx.binary('abs', viscous)
    common = target, distance, inverse, spring_direction, drag
    _, loss = _segment(cx, start, departing, *common, commit=False)
    cx.release(departing)
    state, work = _segment(cx, initial, length, *common, commit=True)
    for tile in (*common, initial, length):
        cx.release(tile)
    cx.issue('add', loss, loss, work)
    cx.release(work)
    released = cx.binary('sub', start, state)
    cx.issue('add', start, start, state)
    cx.issue('mul', released, released, stiffness)
    cx.issue('scale', released, released, 0.5)
    cx.issue('mul', released, released, start)
    cx.release(start)
    cx.issue('add', loss, loss, released)
    cx.release(released)
    negative = cx.binary('lt', loss, 0.)
    cx.issue('copy_if', loss, zero, negative)
    cx.release(negative)

    resistance = cx.binary('mul', stiffness, state)
    cx.issue('add', resistance, resistance, viscous)
    cx.release(viscous)
    engaged = cx.binary('abs', side)
    cx.issue('copy_if', engaged, bilateral, bilateral)
    friction = cx.select(engaged, resistance, 0.)
    cx.release(resistance)
    cx.release(engaged)
    net = cx.binary('sub', fields['command'], friction)
    pushes = cx.binary('mul', side, net)
    cx.issue('greater', pushes, pushes, zero)
    cx.issue('copy_if', pushes, bilateral, bilateral)
    force = cx.select(pushes, net, 0.)
    for tile in (net, pushes, bilateral, zero):
        cx.release(tile)
    load = _load(cx, fields['actuator_moment'], force)
    side_out = cx.temp(*side.shape, nl.int32)
    cx.issue('copy', side_out, side)
    cx.release(side)
    return end, side_out, state, friction, force, load, loss


def build(m=None, G=1, *, nu=None, nv=None):
    """Specialize the standalone array interface on drive and load dimensions."""
    if m is not None:
        nu = m.nu if nu is None else nu
        nv = m.nv if nv is None else nv
        return m.cache((__name__, G, nu, nv), lambda: build(G=G, nu=nu, nv=nv))
    if type(nu) is not int or type(nv) is not int or min(nu, nv) < 1:
        raise ValueError('expected positive nu and nv')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = 1 if name in ('timestep', 'reset') else nu
        width = nv if name == 'actuator_moment' else 1
        dtype = nl.int32 if name in ('side', 'reset') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    outputs = tuple(tile.slot for tile in emit(cx, cx.fields))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(offset, velocity, command, side, displacement, timestep, gap, stiffness,
               static_friction, dynamic_friction, stribeck_velocity, viscous, actuator_moment, reset):
        inputs = (offset, velocity, command, side, displacement, timestep, gap, stiffness,
                  static_friction, dynamic_friction, stribeck_velocity, viscous, actuator_moment, reset)
        slots = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in ('side', 'reset') else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)
