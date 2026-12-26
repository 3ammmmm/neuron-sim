"""Shared-shaft braking with one electrical store per environment."""

from collections import namedtuple
from functools import wraps

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('drive_brake_blend',
                  ('shaft_velocity', 'inertia', 'shaft_id', 'brake_request', 'speed', 'brake', 'friction_limit',
                   'energy', 'capacity', 'charge_limit', 'dt', 'cutoff', 'efficiency', 'drive_force', 'enabled'),
                  ('actuator_force', 'drive_force', 'regen_force', 'friction_force', 'shaft_velocity',
                   'recovered_energy', 'heat', 'energy', 'unmet_force'))
BlendResult = namedtuple('BlendResult', BINDING.writes)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _stage(function):
    """Keep caller-owned tiles and stage results resident for subsequent emitters."""
    @wraps(function)
    def emit_stage(cx, *args, **kwargs):
        resident = set(range(len(cx.shapes))) - cx.free
        result = function(cx, *args, **kwargs)
        outputs = (result,) if isinstance(result, _conv.Tile) else result
        resident.update(tile.slot for tile in outputs)
        for slot in set(range(len(cx.shapes))) - cx.free - resident:
            rows, width = cx.shapes[slot][2:]
            cx.release(_conv.Tile(slot, 0, rows, 0, width))
        return result

    return emit_stage


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


@_stage
def _ratio(cx, amount, total):
    positive = cx.binary('greater', total, cx.binary('fill', total, 0.))
    safe = cx.select(positive, total, 1.)
    inverse = _inverse(cx, safe)
    result = cx.binary('mul', amount, inverse)
    return cx.select(positive, result, 0.)


def _minimum(cx, left, right):
    mask = cx.binary('greater', left, right)
    result = cx.select(mask, right, left)
    cx.release(mask)
    return result


def _sum(cx, values, out):
    cx.issue('copy', out, values.rows(0, 1))
    for row in range(1, values.shape[0]):
        cx.issue('add', out, out, values.rows(row, 1))


def _reduce(cx, masks, values):
    total = cx.temp(len(masks), 1)
    terms = cx.temp(*values.shape)
    for axis, mask in enumerate(masks):
        cx.issue('mul', terms, values, mask)
        _sum(cx, terms, total.rows(axis, 1))
    cx.release(terms)
    return total


def _gather(cx, masks, values):
    slots = cx.binary('mul_rows', masks[0], values.rows(0, 1))
    for axis, mask in enumerate(masks[1:], 1):
        term = cx.binary('mul_rows', mask, values.rows(axis, 1))
        cx.issue('add', slots, slots, term)
        cx.release(term)
    return slots


@_stage
def _curve(cx, magnitude, speed, brake):
    """Select the interval first, then interpolate once per slot."""
    endpoints = [cx.binary('copy', table.cols(index)) for table in (speed, brake) for index in (0, 1)]
    for knot in range(1, speed.shape[1] - 1):
        later = cx.binary('greater', magnitude, speed.cols(knot))
        for index, tile in enumerate(endpoints):
            table = speed if index < 2 else brake
            cx.issue('copy_if', tile, table.cols(knot + index % 2), later)
        cx.release(later)
    start, end, low, high = endpoints
    distance = cx.binary('sub', _minimum(cx, magnitude, end), start)
    span = cx.binary('sub', end, start)
    fraction = cx.binary('mul', distance, _inverse(cx, span))
    complement = cx.binary('sub', cx.binary('fill', fraction, 1.), fraction)
    limit = cx.binary('add', cx.binary('mul', low, complement), cx.binary('mul', high, fraction))
    return cx.select(cx.binary('greater', end, magnitude), limit, high)


@_stage
def _allocate(cx, potential, energy, capacity, charge_limit, dt, efficiency):
    op = cx.binary
    total = cx.temp(1, 1)
    _sum(cx, potential, total)
    wanted = op('mul', total, efficiency)
    room = op('sub', capacity, energy)
    budget = _minimum(cx, room, op('mul', charge_limit, dt))
    limited = op('greater', wanted, budget)
    scale = cx.select(limited, _ratio(cx, budget, wanted), 1.)
    accepted = cx.select(limited, budget, wanted)
    end = cx.select(op('greater', room, accepted), op('add', energy, accepted), capacity)
    return scale, end


@_stage
def _solve(cx, magnitude, inverse, dt, target, candidate, pads, potential, scale):
    """With saturated pads, take the smaller non-reversing root in rationalized form."""
    op = cx.binary
    regen = op('mul_rows', candidate, scale)
    gap = op('sub', target, regen)
    short = op('mul_rows', op('greater', gap, pads), op('lt', scale, 1.))
    work = cx.select(short, op('mul_rows', potential, scale), 0.)
    twice_work = op('scale', work, 2.)
    delta = op('mul', op('mul_rows', pads, dt), inverse)
    base = cx.select(short, op('sub', magnitude, op('scale', delta, .5)), 0.)
    disc = op('sub', op('mul', base), op('mul', twice_work, inverse))
    positive = op('greater', disc, op('fill', disc, 0.))
    root = op('mul', disc, emit_rsqrt(cx, cx.select(positive, disc, 1.)))
    denom = op('mul_rows', op('add', base, cx.select(positive, root, 0.)), dt)
    regen = cx.select(short, _ratio(cx, twice_work, denom), regen)
    drag = cx.select(short, pads, gap)
    actual = cx.select(short, op('add', regen, drag), target)
    return regen, drag, actual


@_stage
def emit(cx, shaft_velocity, inertia, shaft_id, brake_request, speed, brake, friction_limit,
         energy, capacity, charge_limit, dt, cutoff, efficiency, drive_force, enabled):
    """Emit one frame on resident tiles; only the three axis lengths are static."""
    op = cx.binary
    count = shaft_velocity.shape[0]
    previous = op('le', shaft_id, 0)
    masks = [previous]
    for axis in range(1, count):
        prefix = op('le', shaft_id, axis)
        masks.append(op('sub', prefix, previous))
        if axis > 1:
            cx.release(previous)
        previous = prefix

    active = op('copy', enabled)
    demand = _reduce(cx, masks, cx.select(active, brake_request, 0.))
    braking = op('greater', demand, op('fill', demand, 0.))
    drive = cx.select(active, drive_force, 0.)
    drive = cx.select(_gather(cx, masks, braking), op('fill', drive, 0.), drive)
    magnitude = op('abs', shaft_velocity)
    slot_speed = _gather(cx, masks, magnitude)
    available = op('mul', active, op('greater', slot_speed, cutoff))
    motor = cx.select(available, _curve(cx, slot_speed, speed, brake), 0.)
    friction = cx.select(active, friction_limit, 0.)
    motors = _reduce(cx, masks, motor)
    pads = _reduce(cx, masks, friction)

    inverse = _inverse(cx, inertia)

    def change(torque):
        return op('mul', op('mul_rows', torque, dt), inverse)

    stop = op('mul_rows', op('mul', inertia, magnitude), _inverse(cx, dt))
    target = _minimum(cx, _minimum(cx, demand, stop), op('add', motors, pads))
    candidate = _minimum(cx, target, motors)
    mean = op('sub', magnitude, op('scale', change(target), .5))
    potential = op('mul_rows', op('mul', candidate, mean), dt)
    scale, end = _allocate(cx, potential, energy, capacity, charge_limit, dt, efficiency)
    regen, drag, actual = _solve(cx, magnitude, inverse, dt, target, candidate, pads, potential, scale)
    unmet = op('sub', demand, actual)

    remaining = op('sub', magnitude, change(actual))
    moving = op('mul', op('greater', stop, actual), op('greater', remaining, op('fill', remaining, 0.)))
    remaining = cx.select(moving, remaining, 0.)
    negative = op('lt', shaft_velocity, 0.)
    slowed = cx.select(negative, op('neg', remaining), remaining)
    driven = op('add', shaft_velocity, change(_reduce(cx, masks, drive)))
    updated = cx.select(braking, cx.select(moving, slowed, 0.), driven)

    def distribute(torque, limits, totals):
        signed = cx.select(negative, torque, op('neg', torque))
        share = _ratio(cx, limits, _gather(cx, masks, totals))
        return op('mul', _gather(cx, masks, signed), share)

    regen_force = distribute(regen, motor, motors)
    friction_force = distribute(drag, friction, pads)
    travel = _gather(cx, masks, op('mul_rows', op('scale', op('add', magnitude, remaining), .5), dt))
    recovered = op('mul_rows', op('mul', op('abs', regen_force), travel), efficiency)
    heat = op('mul', op('abs', friction_force), travel)
    force = op('add', op('add', drive, regen_force), friction_force)
    return force, drive, regen_force, friction_force, updated, recovered, heat, end, unmet


def build(m=None, G=1, *, nshaft=1, nslot=1, nknots=2):
    if m is not None:
        return m.cache((__name__, G, nshaft, nslot, nknots),
                       lambda: build(G=G, nshaft=nshaft, nslot=nslot, nknots=nknots))
    if min(nshaft, nslot) < 1 or nknots < 2:
        raise ValueError('expected shafts, slots and at least two knots')
    cx = _conv.Context(G)
    inputs = []
    for name in BINDING.reads:
        rows = nshaft if name in ('shaft_velocity', 'inertia') else nslot
        if name in ('energy', 'capacity', 'charge_limit', 'dt', 'efficiency'):
            rows = 1
        width = nknots if name in ('speed', 'brake') else 1
        dtype = nl.int32 if name in ('shaft_id', 'enabled') else nl.float32
        inputs.append(cx.temp(rows, width, dtype))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def kernel(shaft_velocity, inertia, shaft_id, brake_request, speed, brake, friction_limit,
               energy, capacity, charge_limit, dt, cutoff, efficiency, drive_force, enabled):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        fields = (shaft_velocity, inertia, shaft_id, brake_request, speed, brake, friction_limit,
                  energy, capacity, charge_limit, dt, cutoff, efficiency, drive_force, enabled)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    physical = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(inputs)], physical)


def bind(shaft_velocity, inertia, shaft_id, brake_request, speed, brake, friction_limit,
         energy, capacity, charge_limit, dt, *, cutoff=0, efficiency=1, drive_force=0, enabled=True):
    """Pack valid inputs for Kernel.batches; no shaft grouping on the host."""
    velocity, request = map(np.asarray, (shaft_velocity, brake_request))
    if velocity.dtype != np.float32 or request.dtype != np.float32:
        raise TypeError('expected float32 shaft_velocity and brake_request')
    nenv, nshaft = velocity.shape
    slots = request.shape
    indices = np.asarray(shaft_id)
    if request.ndim != 2 or slots[0] != nenv or indices.shape != slots[1:] or indices.dtype.kind not in 'iu':
        raise ValueError('invalid slot shape or shaft indices')
    if (indices < 0).any() or (indices >= nshaft).any() or np.asarray(enabled).dtype != np.bool_:
        raise ValueError('invalid shaft indices or mask')
    curves = np.asarray(speed, np.float32)
    if curves.ndim != 2 or curves.shape[0] != slots[1] or curves.shape != np.shape(brake):
        raise ValueError('invalid speed and brake curves')

    def pack(value, shape=(nenv,)):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    return _Data(nenv, np.float32, velocity, pack(inertia, velocity.shape), np.broadcast_to(indices, slots),
                 request, pack(curves, (nenv, *curves.shape)), pack(brake, (nenv, *curves.shape)),
                 pack(friction_limit, slots), pack(energy), pack(capacity), pack(charge_limit), pack(dt),
                 pack(cutoff, slots), pack(efficiency), pack(drive_force, slots), np.broadcast_to(enabled, slots),
                 np.empty_like(request), np.empty_like(request), np.empty_like(request), np.empty_like(request),
                 np.empty_like(request), np.empty_like(velocity))


def run(*args, G=1, **kwargs):
    data = bind(*args, **kwargs)
    program = build(G=G, nshaft=data.shaft_velocity.shape[1], nslot=data.speed.shape[1], nknots=data.speed.shape[2])
    state = program.simulate(data)
    return BlendResult(*(getattr(state, name) for name in BINDING.writes))
