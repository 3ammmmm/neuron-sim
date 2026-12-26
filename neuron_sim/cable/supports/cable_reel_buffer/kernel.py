"""Joint drum and slider projection on independent device lanes."""

from collections import namedtuple
from math import isfinite, prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.supports.cable_end_buffer.kernel import _travel
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.cable.supports.cable_reel_buffer.static import BINDING
from neuron_sim.types import make_data_class

CableReelBuffer = namedtuple('CableReelBuffer', BINDING.writes)
_EXTRA = tuple(name for name in BINDING.writes if name not in BINDING.reads)
_Data = make_data_class(BINDING.reads + _EXTRA)


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _clip(cx, value, lower, upper):
    for left, right, bound in ((lower, value, lower), (value, upper, upper)):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', value, bound, outside)
        cx.release(outside)


def _project(cx, free, inverse):
    fields = cx.fields
    span, weight, reel, lower, upper, dt = (fields[name] for name in (
        'predicted_length', 'inv_mass', 'length', 'lower', 'upper', 'dt'))
    movable = cx.binary('greater', upper, lower)
    reach = cx.binary('add', reel, upper)
    blocked = cx.binary('greater', span, reach)
    cx.release(reach)
    cx.issue('le', movable, movable, 0.)
    cx.issue('add', blocked, blocked, movable)
    cx.release(movable)
    fixed = cx.binary('le', weight, 0.)
    cx.issue('ge', blocked, blocked, 1.)
    cx.issue('mul', blocked, blocked, fixed)
    fields['no_response'] = cx.temp(*free.shape, nl.int32)
    cx.issue('copy', fields['no_response'], blocked)
    unloaded = cx.binary('copy', free)
    _clip(cx, unloaded, lower, upper)
    reach = cx.binary('add', reel, unloaded)
    loaded = cx.binary('greater', span, reach)
    cx.release(reach)
    cx.issue('le', blocked, blocked, 0.)
    cx.issue('mul', loaded, loaded, blocked)
    cx.release(blocked)

    gap = cx.binary('sub', span, reel)
    excess = cx.binary('sub', gap, free)
    positive = cx.binary('greater', gap, free)
    cx.issue('mul', excess, excess, positive)
    cx.release(positive)
    dt2 = cx.binary('mul', dt, dt)
    denominator = cx.binary('add', weight, inverse)
    cx.issue('mul', denominator, dt2, denominator)
    pull = emit_div(cx, excess, denominator, seed=_exact, steps=0)
    cx.release(excess)
    offset = cx.binary('mul', dt2, pull)
    cx.issue('mul', offset, offset, inverse)
    cx.issue('add', offset, free, offset)
    cx.issue('copy_if', offset, gap, fixed)
    cx.release(gap)
    cx.release(free)
    _clip(cx, offset, lower, upper)
    interior = cx.binary('greater', offset, lower)
    below = cx.binary('greater', upper, offset)
    cx.issue('mul', interior, interior, below)
    cx.release(below)
    cx.issue('add', interior, interior, fixed)
    limited = cx.binary('le', interior, 0.)
    cx.release(interior)
    cx.release(fixed)
    cx.issue('mul', denominator, dt2, weight)
    cx.release(dt2)
    safe = cx.select(limited, denominator, 1.)
    cx.release(denominator)
    reach = cx.binary('add', reel, offset)
    residual = cx.binary('sub', span, reach)
    cx.release(reach)
    positive = cx.binary('ge', residual, 0.)
    cx.issue('mul', residual, residual, positive)
    cx.release(positive)
    constrained = emit_div(cx, residual, safe, seed=_exact, steps=0)
    cx.release(residual)
    cx.release(safe)
    cx.issue('copy_if', pull, constrained, limited)
    cx.release(limited)
    cx.release(constrained)
    fields['tension'] = cx.select(loaded, pull, 0.)
    cx.release(pull)
    cx.issue('copy_if', unloaded, offset, loaded)
    cx.release(offset)
    cx.release(loaded)
    return unloaded


def emit(cx):
    fields = cx.fields
    old, entry, speed, mass, spring, dt = (fields[name] for name in (
        'length', 'displacement', 'buffer_speed', 'mass', 'stiffness', 'dt'))
    command = cx.binary('mul', fields['speed'], dt)
    reel = fields['length'] = cx.binary('add', old, command)
    _clip(cx, reel, fields['min_length'], fields['max_length'])
    actual = fields['actual_change'] = cx.binary('sub', reel, old)
    cx.release(old)
    fields['unexecuted'] = cx.binary('sub', command, actual)
    cx.release(command)
    inverse = emit_recip(cx, mass, seed=_exact, steps=0)
    restoring = cx.binary('mul', spring, entry)
    cx.issue('neg', restoring, restoring)
    drag = cx.binary('mul', fields['damping'], speed)
    cx.issue('sub', restoring, restoring, drag)
    cx.release(drag)

    def advance(force):
        rate = cx.binary('mul', dt, force)
        cx.issue('mul', rate, rate, inverse)
        cx.issue('add', rate, speed, rate)
        return rate

    free = advance(restoring)
    cx.issue('mul', free, dt, free)
    cx.issue('add', free, entry, free)
    offset = _project(cx, free, inverse)
    tension = fields['tension']
    drive = cx.binary('add', tension, restoring)
    rate = advance(drive)
    cx.release(inverse)
    stopped = _travel(cx, offset, rate)
    momentum = cx.binary('mul', mass, speed)
    arrest = emit_div(cx, momentum, dt, seed=_exact, steps=0)
    cx.release(momentum)
    cx.issue('neg', arrest, arrest)
    cx.issue('sub', drive, arrest, drive)
    fields['stop_force'] = cx.select(stopped, drive, 0.)
    cx.release(drive)
    cx.issue('sub', arrest, arrest, tension)
    cx.issue('copy_if', restoring, arrest, stopped)
    cx.release(arrest)
    fields['support_reaction'] = restoring
    zero = cx.binary('fill', rate, 0.)
    cx.issue('copy_if', rate, zero, stopped)
    cx.release(zero)
    cx.release(stopped)
    cx.release(speed)
    fields.update(displacement=offset, buffer_speed=rate)
    travel = cx.binary('sub', offset, entry)
    fields['effective_length'] = cx.binary('add', reel, offset)
    fields['effective_change'] = cx.binary('add', actual, travel)
    fields['support_work'] = cx.binary('mul', restoring, travel)
    cx.release(travel)
    work = fields['work'] = cx.binary('mul', tension, actual)
    cx.issue('neg', work, work)
    energy = fields['energy_change'] = cx.binary('mul', offset, offset)
    cx.issue('mul', entry, entry, entry)
    cx.issue('sub', energy, energy, entry)
    cx.release(entry)
    cx.issue('mul', energy, spring, energy)
    cx.issue('scale', energy, energy, 0.5)


def build(nspan=1, G=1):
    if type(nspan) is not int or nspan < 1:
        raise ValueError('expected a positive span count')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(nspan, 1)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(predicted_length, inv_mass, length, speed, min_length, max_length,
               displacement, buffer_speed, mass, stiffness, damping, lower, upper, dt):
        inputs = (predicted_length, inv_mass, length, speed, min_length, max_length,
                  displacement, buffer_speed, mass, stiffness, damping, lower, upper, dt)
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

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)])


def _pack(predicted_length, inv_mass, length, speed, min_length, max_length,
          displacement, buffer_speed, mass, stiffness, damping, lower, upper, dt):
    if predicted_length.ndim < 1 or predicted_length.dtype != np.float32:
        raise ValueError('expected float32 predicted_length (nenv, ...)')
    shape = predicted_length.shape
    values = (predicted_length, inv_mass, length, speed, min_length, max_length,
              displacement, buffer_speed, mass, stiffness, damping, lower, upper, dt)
    inputs = {name: np.broadcast_to(np.asarray(value, np.float32), shape)
              for name, value in zip(BINDING.reads, values, strict=True)}
    if not all(isfinite(item) for value in inputs.values() for item in value.flat):
        raise ValueError('expected finite inputs')
    if any(item <= 0 for name in ('mass', 'dt') for item in inputs[name].flat) or any(
            item < 0 for name in ('predicted_length', 'inv_mass', 'min_length', 'stiffness', 'damping')
            for item in inputs[name].flat):
        raise ValueError('invalid mass, time, length or coefficient')
    bounds = ('min_length', 'length', 'max_length', 'lower', 'displacement', 'upper')
    for minimum, reel, maximum, low, entry, high in zip(*(inputs[name].flat for name in bounds), strict=True):
        if minimum < -low or not minimum <= reel <= maximum or not low <= entry <= high:
            raise ValueError('invalid reel or buffer travel')
    types = {'limit': np.int8, 'released': bool, 'no_response': bool}
    outputs = [np.empty(shape, types.get(name, np.float32)) for name in _EXTRA]
    return _Data(shape[0], predicted_length.dtype, *inputs.values(), *outputs)


def run(predicted_length, inv_mass, length, speed, min_length, max_length,
        displacement, buffer_speed, mass, stiffness, damping, lower, upper, dt):
    data = _pack(predicted_length, inv_mass, length, speed, min_length, max_length,
                 displacement, buffer_speed, mass, stiffness, damping, lower, upper, dt)
    result = build(prod(predicted_length.shape[1:])).simulate(data) if predicted_length.size else data
    return CableReelBuffer(*(getattr(result, name) for name in BINDING.writes))
