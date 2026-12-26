"""Single-sweep cable handoff, with runtime ownership and ordered support loads."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.cable.supports.cable_reel_handoff.static import BINDING
from neuron_sim.types import make_data_class

CableReelHandoff = namedtuple('CableReelHandoff', BINDING.writes)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_ENDS = {'interval', 'actual_change', 'endpoint_position', 'endpoint_velocity', 'support_reaction'}
_VECTORS = {'position', 'velocity', 'endpoint_position', 'endpoint_velocity', 'cable_force', 'external_force',
            'release_position', 'release_velocity', 'cable_reaction', 'received_impulse', 'release_impulse',
            'holding_impulse', 'support_reaction'}
_MASKS = {'held', 'release', 'captured'}
_INTS = {'mass_id', 'end'}


def _shape(name, nmass):
    rows = 1 if name == 'dt' else 2 if name in _ENDS else nmass
    return rows, 3 if name in _VECTORS else 1


def _xyz(cx, scalar):
    vector = cx.temp(scalar.shape[0], 3)
    for axis in range(3):
        cx.issue('copy', vector.cols(axis), scalar)
    return vector


def _reduce(cx, impulse, high, dt, moving):
    total = cx.temp(2, 3)
    cx.issue('fill', total, total, 0.)
    low = cx.binary('lt', high, 0.5)
    for side, mask in enumerate((low, high)):
        terms = cx.select(mask, impulse, 0.)
        target = total.rows(side, 1)
        for index in range(terms.shape[0]):
            cx.issue('add', target, target, terms.rows(index, 1))
        cx.release(terms)
    inverse = emit_recip_or(cx, dt, moving, 0.)
    return cx.binary('mul_rows', total, _xyz(cx, inverse))


def emit(cx):
    resident = set(range(len(cx.shapes))) - cx.free
    fields = cx.fields
    op = cx.binary
    high = op('copy', fields['end'])
    one = op('fill', high, 1.)
    ones = _xyz(cx, one)
    high_xyz = _xyz(cx, high)

    def at_end(tile):
        unit, mask = (one, high) if tile.shape[1] == 1 else (ones, high_xyz)
        result = op('mul_rows', unit, tile.rows(0, 1))
        other = op('mul_rows', unit, tile.rows(1, 1))
        cx.issue('copy_if', result, other, mask)
        cx.release(other)
        return result

    interval = fields['interval']
    change = fields['actual_change']
    final = cx.temp(2, 1)
    for side, action in enumerate(('sub', 'add')):
        cx.issue(action, final.rows(side, 1), interval.rows(side, 1), change.rows(side, 1))
    dt = fields['dt']
    moving = op('greater', dt, op('fill', dt, 0.))
    step = op('mul_rows', one, dt)
    advance = op('mul_rows', one, moving)
    release = fields['release']
    locked = op('sub', op('copy', fields['held']), op('copy', release))
    free = op('sub', one, locked)
    start = cx.select(release, fields['release_arc'], fields['arc_length'])
    sign = op('sub', one, op('scale', high, 2.))
    gap = op('mul', sign, op('sub', start, at_end(interval)))
    drift = op('mul', fields['relative_speed'], step)
    inward = op('neg', at_end(change))
    closing = op('sub', inward, op('mul', sign, drift))
    zero = op('fill', one, 0.)
    approaching = op('mul', free, op('greater', closing, zero))
    hit = op('sub', one, op('greater', gap, closing))
    cx.issue('mul', hit, hit, approaching)
    held = op('add', locked, hit)
    partial = op('mul', hit, op('greater', closing, gap))
    ratio = op('mul', gap, emit_recip_or(cx, closing, partial, 0.))
    fraction = cx.select(partial, ratio, op('mul', free, advance))
    duration = op('mul', fraction, step)
    boundary = at_end(final)
    arc = cx.select(held, boundary, op('add', start, drift))
    remaining = op('mul', sign, op('sub', arc, boundary))
    unused = op('mul', op('sub', one, fraction), cx.select(op('greater', inward, zero), inward, 0.))

    released = _xyz(cx, op('copy', release))
    position = cx.select(released, fields['release_position'], fields['position'])
    entry = fields['velocity']
    velocity = cx.select(released, fields['release_velocity'], entry)
    speed = at_end(fields['endpoint_velocity'])
    weight = _xyz(cx, fields['mass'])
    force = fields['cable_force']
    external = fields['external_force']
    acceleration = op('mul', op('add', force, external), _xyz(cx, emit_recip(cx, fields['mass'])))
    time = _xyz(cx, duration)
    before = op('add', velocity, op('mul', time, acceleration))
    midpoint = op('add', velocity, op('mul', op('scale', time, 0.5), acceleration))
    point = op('add', position, op('mul', time, midpoint))
    received = cx.select(_xyz(cx, hit), op('mul', weight, op('sub', before, speed)), 0.)
    outgoing = cx.select(released, op('mul', weight, op('sub', entry, velocity)), 0.)
    carry = cx.select(_xyz(cx, op('mul', locked, advance)), op('mul', weight, op('sub', entry, speed)), 0.)
    holding = op('add', op('mul', _xyz(cx, op('sub', step, duration)), external), carry)
    impulse = op('add', op('add', received, outgoing), holding)
    reaction = _reduce(cx, impulse, high_xyz, dt, moving)
    fixed = _xyz(cx, op('mul', held, advance))
    cx.issue('copy_if', point, at_end(fields['endpoint_position']), fixed)
    cx.issue('copy_if', before, speed, fixed)
    for name, mask in (('held', held), ('captured', hit)):
        fields[name] = cx.temp(*mask.shape, nl.int32)
        cx.issue('copy', fields[name], mask)
    fields.update(arc_length=arc, position=point, velocity=before, interval=final, active_time=duration,
                  remaining=remaining, unused_travel=unused,
                  cable_reaction=op('mul', op('neg', force), _xyz(cx, fraction)),
                  received_impulse=received, release_impulse=outgoing, holding_impulse=holding,
                  support_reaction=reaction)
    resident.update(tile.slot for tile in fields.values())
    for slot in set(range(len(cx.shapes))) - cx.free - resident:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def build(nmass, G=1):
    if type(nmass) is not int or nmass < 1:
        raise ValueError('expected positive mass count')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        dtype = nl.int32 if name in _INTS or name in _MASKS else nl.float32
        cx.fields[name] = cx.temp(*_shape(name, nmass), dtype)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(mass_id, end, held, arc_length, position, velocity, interval, mass, relative_speed, actual_change,
               endpoint_position, endpoint_velocity, cable_force, external_force, dt, release, release_arc,
               release_position, release_velocity):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (mass_id, end, held, arc_length, position, velocity, interval, mass, relative_speed, actual_change,
                  endpoint_position, endpoint_velocity, cable_force, external_force, dt, release, release_arc,
                  release_position, release_velocity)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            results.append(target)
        return tuple(results)

    types = tuple(np.int32 if name in _INTS or name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def _pack(mass_id, end, held, arc_length, position, velocity, interval, mass, relative_speed, actual_change,
          endpoint_position, endpoint_velocity, cable_force, external_force, dt, release=False, release_arc=None,
          release_position=None, release_velocity=None):
    inputs = locals()
    arc = np.asarray(arc_length)
    if arc.dtype != np.float32 or arc.ndim != 2:
        raise ValueError('expected float32 arc_length (env, mass)')
    count, nmass = arc.shape
    fields = {}
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        rows, width = _shape(name, nmass)
        shape = (count,) if name == 'dt' else (count, rows) if width == 1 else (count, rows, width)
        dtype = bool if name in _MASKS else np.int32 if name in _INTS else np.float32
        if name not in inputs:
            fields[name] = np.empty(shape, dtype)
            continue
        value = inputs[name]
        if name.startswith('release_'):
            if not fields['release'].any():
                value = 0.
            elif value is None:
                raise ValueError('release requires arc, position and velocity')
        array = np.broadcast_to(value, shape)
        if name in _INTS and (array.dtype.kind not in 'iu' or any(not 0 <= item <= 2147483647 for item in array.flat)):
            raise ValueError('expected nonnegative int32 identifiers')
        if name in _MASKS and array.dtype != bool:
            raise ValueError('expected boolean masks')
        fields[name] = array.astype(dtype, copy=False)
        if not np.isfinite(fields[name]).all():
            raise ValueError('expected finite handoff data')
    data = _Data(count, arc.dtype, **fields)
    if any(len(set(row)) != nmass for row in data.mass_id) or (data.end > 1).any():
        raise ValueError('expected unique IDs and binary ends')
    if (data.mass <= 0).any() or (data.dt < 0).any() or data.actual_change[data.dt == 0].any():
        raise ValueError('invalid mass, step or travel')
    if data.release[~data.held].any() or data.release[data.dt == 0].any():
        raise ValueError('release requires a held mass and positive dt')
    if (data.interval[:, 0] > data.interval[:, 1]).any():
        raise ValueError('crossed material boundaries')
    for mask, coord in ((~data.held, arc), (data.release, data.release_arc)):
        if (mask & ((coord < data.interval[:, :1]) | (coord > data.interval[:, 1:]))).any():
            raise ValueError('free mass outside material interval')
    return data


def run(mass_id, end, held, arc_length, position, velocity, interval, mass, relative_speed, actual_change,
        endpoint_position, endpoint_velocity, cable_force, external_force, dt, release=False, release_arc=None,
        release_position=None, release_velocity=None):
    data = _pack(**locals())
    result = build(data.arc_length.shape[1]).simulate(data)
    if ((result.arc_length < result.interval[:, :1]) | (result.arc_length > result.interval[:, 1:])).any():
        raise ValueError('crossed material boundary')
    return CableReelHandoff(*(getattr(result, name) for name in BINDING.writes))
