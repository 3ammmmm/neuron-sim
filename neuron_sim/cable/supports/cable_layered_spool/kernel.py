"""Finite layered cable drums with resident angle and velocity state."""

from math import floor, prod, tau
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class


class CableLayeredSpool(NamedTuple):
    angle: np.ndarray
    angular_velocity: np.ndarray
    layer: np.ndarray
    progress: np.ndarray
    radius: np.ndarray
    wound_length: np.ndarray
    actual_change: np.ndarray
    load_torque: np.ndarray


BINDING = Binding('cable_layered_spool', (
    'angle', 'angular_velocity', 'drive_torque', 'tension', 'core_radius', 'width',
    'diameter', 'layers', 'inertia', 'dt'), CableLayeredSpool._fields)
_SpoolData = make_data_class((*BINDING.reads, *BINDING.writes[2:]))


def _exact_seed(cx, value):
    return cx.binary('recip_exact', value)


def emit(cx):
    """Bind fresh outputs, leaving caller-owned input slots intact."""
    angle, speed, drive, tension, core, width, diameter, layers, inertia, dt = (
        cx.fields[name] for name in BINDING.reads)
    op, choose = cx.binary, cx.select
    owned = set(range(len(cx.shapes))) - cx.free

    def retain(*tiles):
        live = owned.union(tile.slot for tile in tiles)
        for slot, shape in enumerate(cx.shapes):
            if slot not in live and slot not in cx.free:
                cx.release(_conv.Tile(slot, 0, shape[2], 0, shape[3]))

    def rounded_integer(quotient):
        nearest = cx.temp(*quotient.shape, nl.int32)
        cx.issue('copy', nearest, quotient)
        return op('copy', nearest)

    ratio = prim_recip.emit_div(cx, width, diameter, seed=_exact_seed, steps=0)
    nearest = rounded_integer(ratio)
    turns = op('sub', nearest, op('greater', nearest, ratio))
    turns = choose(op('lt', turns, 1.), op('fill', turns, 1.), turns)
    span = op('scale', turns, tau)
    capacity = op('mul', layers, span)
    inverse = prim_recip.emit_recip(cx, span)
    last_layer = op('offset', layers, -1.)
    retain(span, capacity, inverse, last_layer)

    def geometry(position):
        nearest = rounded_integer(op('mul', position, inverse))
        index = op('sub', nearest, op('greater', op('mul', nearest, span), position))
        index = choose(op('greater', index, last_layer), last_layer, index)
        return index, op('add', core, op('mul', op('offset', index, .5), diameter))

    initial, arm = geometry(angle)
    load = op('mul', op('neg', tension), arm)
    impulse = op('mul', dt, op('add', drive, load))
    delta = prim_recip.emit_div(cx, impulse, inertia, seed=_exact_seed, steps=0)
    velocity = op('add', speed, delta)
    retain(span, capacity, inverse, last_layer, initial, arm, load, velocity)

    trial = op('add', angle, op('mul', dt, velocity))
    zero = op('fill', angle, 0.)
    empty = op('le', trial, 0.)
    full = op('ge', op('sub', trial, capacity), 0.)
    end = choose(full, capacity, choose(empty, zero, trial))
    outward = op('add', op('mul', empty, op('lt', velocity, 0.)),
                 op('mul', full, op('greater', velocity, zero)))
    stopped = op('mul', outward, op('greater', dt, zero))
    cx.issue('copy_if', velocity, zero, stopped)
    retain(span, inverse, last_layer, initial, arm, load, velocity, end, full)

    layer, radius = geometry(end)
    layer_id = cx.temp(*angle.shape, nl.int32)
    cx.issue('copy', layer_id, layer)
    base = op('mul', layer, span)
    offset = choose(full, span, op('sub', end, base))
    progress = choose(full, op('fill', angle, 1.), op('mul', offset, inverse))
    mean = op('add', core, op('mul', op('scale', layer, .5), diameter))
    wound = op('add', op('mul', base, mean), op('mul', offset, radius))
    retain(span, initial, arm, layer, end, velocity, layer_id, progress, radius, wound, load)

    winding = op('greater', end, angle)
    lower, upper = choose(winding, initial, layer), choose(winding, layer, initial)
    low_angle, high_angle = choose(winding, angle, end), choose(winding, end, angle)
    first = op('mul', op('sub', op('mul', op('offset', lower, 1.), span), low_angle),
               choose(winding, arm, radius))
    last = op('mul', op('sub', high_angle, op('mul', upper, span)), choose(winding, radius, arm))
    count = op('sub', upper, lower)
    middle = op('scale', op('mul', op('mul', op('offset', count, -1.), span), op('add', arm, radius)), .5)
    distance = op('add', op('add', first, middle), last)
    travel = choose(count, choose(winding, op('neg', distance), distance), op('mul', op('sub', angle, end), arm))
    outputs = end, velocity, layer_id, progress, radius, wound, travel, load
    retain(*outputs)
    cx.fields.update(zip(BINDING.writes, outputs, strict=True))


def build(nspool=1, G=1):
    """Specialize only the number of independent drums and group width."""
    if type(nspool) is not int or nspool < 1:
        raise ValueError('expected a positive spool count')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(nspool, 1)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(angle, angular_velocity, drive_torque, tension, core_radius, width, diameter, layers, inertia, dt):
        inputs = (angle, angular_velocity, drive_torque, tension, core_radius, width, diameter, layers, inertia, dt)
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


def _pack(angle, *parameters):
    angle = np.asarray(angle)
    if not angle.ndim or angle.dtype != np.float32:
        raise ValueError('expected batched float32 angle')
    values = [np.broadcast_to(np.asarray(value, np.float32), angle.shape) for value in parameters]
    if not all(np.isfinite(value).all() for value in (angle, *values)):
        raise ValueError('expected finite inputs')
    _, _, tension, core, width, diameter, layers, inertia, dt = values
    if ((core <= 0) | (diameter <= 0) | (width < diameter) | (layers < 1) | (layers % 1 != 0)).any():
        raise ValueError('invalid drum dimensions or layers')
    if ((inertia <= 0) | (dt < 0) | (tension < 0)).any():
        raise ValueError('invalid inertia, timestep or tension')
    if any(not 0 <= position <= count * (np.float32(floor(size / cable)) * tau)
           for position, count, size, cable in zip(angle.flat, layers.flat, width.flat, diameter.flat, strict=True)):
        raise ValueError('angle outside drum capacity')
    return _SpoolData(len(angle), np.float32, angle, *values, np.empty(angle.shape, np.int64),
                      *(np.empty_like(angle) for _ in range(5)))


def run(angle, angular_velocity, drive_torque, tension, core_radius, width, diameter, layers, inertia, dt):
    data = _pack(angle, angular_velocity, drive_torque, tension, core_radius, width, diameter, layers, inertia, dt)
    result = build(prod(data.angle.shape[1:])).simulate(data) if data.angle.size else data
    return CableLayeredSpool(*(getattr(result, name) for name in BINDING.writes))
