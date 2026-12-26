"""Directed capstan wraps with resident material history, time-major within each environment."""

from math import prod, tau
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_trig import emit_atan2, emit_exp
from neuron_sim.types import Binding, make_data_class


class CableCapstan(NamedTuple):
    valid: np.ndarray
    angle: np.ndarray
    arc_length: np.ndarray
    ratio_limit: np.ndarray
    sliding: np.ndarray
    transfer: np.ndarray
    rest_length: np.ndarray
    slip: np.ndarray
    tension: np.ndarray
    force: np.ndarray
    reaction: np.ndarray


BINDING = Binding('cable_capstan', ('direction', 'axis', 'radius', 'winding', 'friction', 'length',
                                    'rest_length', 'stiffness', 'slip'), CableCapstan._fields)
_HISTORY = ('rest_length', 'slip')
_INPUTS = tuple('initial_' + name if name in _HISTORY else name for name in BINDING.reads)
_Data = make_data_class(_INPUTS + BINDING.writes)
_TAIL = {'direction': (2, 3), 'axis': (3,), 'length': (2,), 'rest_length': (2,), 'stiffness': (2,),
         'tension': (2,), 'force': (2, 3), 'reaction': (3,)}
_MASKS = ('valid', 'sliding')
_CUTOFF = 2.**-21


def _unit(cx, vector):
    unit = cx.binary('copy', vector)
    cx.release(_rescale(cx, unit))
    length, valid = _normalize(cx, unit, 0.)
    cx.release(length)
    cx.release(valid)
    return unit


def _geometry(cx, direction, axis, winding):
    normal = _unit(cx, axis)
    tangents = [_unit(cx, direction.cols(start, 3)) for start in (0, 3)]
    radial = [emit_cross(cx, normal, tangent) for tangent in tangents]
    masks = []
    for vector in radial:
        length, mask = _normalize(cx, vector, _CUTOFF)
        cx.release(length)
        masks.append(mask)
    valid = cx.binary('mul', *masks)
    cross = emit_cross(cx, *radial)
    sine = emit_dot3(cx, normal, cross)
    cosine = emit_dot3(cx, *radial)
    for tile in (*masks, normal, cross, *radial):
        cx.release(tile)
    cx.issue('mul', sine, sine, winding)
    magnitude = cx.binary('abs', sine)
    tiny = cx.binary('le', magnitude, _CUTOFF)
    cx.issue('fill', magnitude, magnitude, 0.)
    cx.issue('copy_if', sine, magnitude, tiny)
    turn = emit_atan2(cx, sine, cosine)
    negative = cx.binary('lt', turn, 0.)
    wrapped = cx.binary('offset', turn, tau)
    cx.issue('copy_if', turn, wrapped, negative)
    angle = cx.select(valid, turn, 0.)
    for tile in (sine, cosine, magnitude, tiny, turn, negative, wrapped):
        cx.release(tile)
    return tangents, valid, angle


def _balance(cx, frame, rest, slip, out):
    extension = cx.binary('sub', frame['length'], rest)
    stiffness = frame['stiffness']
    zero = cx.binary('fill', extension, 0.)
    negative = cx.binary('lt', extension, 0.)
    trial = cx.select(negative, zero, extension)
    cx.issue('mul', trial, trial, stiffness)
    cx.release(negative)
    cx.release(zero)
    right = cx.binary('greater', trial.cols(1), trial.cols(0))

    def sides(pair):
        return cx.select(right, pair.cols(1), pair.cols(0)), cx.select(right, pair.cols(0), pair.cols(1))

    high, low = sides(trial)
    inverse = emit_recip(cx, out['ratio_limit'])
    reduced = cx.binary('mul', high, inverse)
    unloaded = cx.binary('le', low, 0.)
    cx.issue('copy_if', reduced, high, unloaded)
    sliding = cx.binary('greater', reduced, low)
    cx.issue('mul', sliding, sliding, out['valid'])
    cx.issue('copy', out['sliding'], sliding)
    for tile in (high, low, reduced, unloaded):
        cx.release(tile)

    stiff_high, stiff_low = sides(stiffness)
    denom = emit_recip(cx, stiff_low)
    cx.issue('mul', denom, denom, stiff_high)
    cx.issue('mul', denom, denom, inverse)
    cx.issue('offset', denom, denom, 1.)
    share = emit_recip(cx, denom)
    total = cx.binary('add', extension.cols(0), extension.cols(1))
    slack = cx.binary('le', total, 0.)
    relaxed = cx.binary('fill', total, 0.)
    cx.issue('copy_if', total, relaxed, slack)
    cx.issue('mul', share, share, total)
    feed = cx.select(right, extension.cols(1), extension.cols(0))
    cx.issue('sub', feed, feed, share)
    signed = cx.binary('neg', feed)
    cx.issue('copy_if', signed, feed, right)
    transfer = out['transfer']
    cx.issue('fill', transfer, transfer, 0.)
    cx.issue('copy_if', transfer, signed, sliding)
    cx.issue('sub', out['rest_length'].cols(0), rest.cols(0), transfer)
    cx.issue('add', out['rest_length'].cols(1), rest.cols(1), transfer)
    cx.issue('add', out['slip'], slip, transfer)
    for tile in (extension, stiff_low, denom, total, slack, relaxed, feed, signed):
        cx.release(tile)

    loaded = cx.binary('mul', stiff_high, share)
    other = cx.binary('mul', loaded, inverse)
    for side, pair in enumerate(((other, loaded), (loaded, other))):
        boundary = cx.select(right, *pair)
        cx.issue('copy_if', trial.cols(side), boundary, sliding)
        cx.issue('mul', out['tension'].cols(side), trial.cols(side), out['valid'])
        cx.release(boundary)
    for tile in (trial, right, inverse, sliding, stiff_high, share, loaded, other):
        cx.release(tile)


def emit(cx, steps=1):
    """Read initial history once; write all frames including the committed history at each step."""
    fields = cx.fields
    rest, slip = fields['rest_length'], fields['slip']
    count = rest.shape[0]
    rows = count * steps
    tangents, valid, angle = _geometry(cx, fields['direction'], fields['axis'], fields['winding'])
    exponent = cx.binary('mul', fields['friction'], angle)
    result = dict(angle=angle, arc_length=cx.binary('mul', fields['radius'], angle), ratio_limit=emit_exp(cx, exponent))
    cx.release(exponent)
    for name in BINDING.writes:
        if name not in result:
            result[name] = cx.temp(rows, prod(_TAIL.get(name, ())), nl.int32 if name in _MASKS else nl.float32)
    cx.issue('copy', result['valid'], valid)
    for start in range(0, rows, count):
        frame = {name: fields[name].rows(start, count) for name in ('length', 'stiffness')}
        out = {name: tile.rows(start, count) for name, tile in result.items()}
        out['valid'] = valid.rows(start, count)
        _balance(cx, frame, rest, slip, out)
        rest, slip = out['rest_length'], out['slip']
    cx.release(valid)
    force = result['force']
    for side, tangent in enumerate(tangents):
        for col in range(3):
            cx.issue('mul', force.cols(3 * side + col), tangent.cols(col), result['tension'].cols(side))
        cx.release(tangent)
    cx.issue('neg', force.cols(3, 3), force.cols(3, 3))
    cx.issue('add', result['reaction'], force.cols(0, 3), force.cols(3, 3))
    fields.update(result)


def build(nwrap=1, G=1, *, steps=1):
    """Specialize only the number of independent wraps and on-chip steps."""
    if any(type(size) is not int or size < 1 for size in (nwrap, steps)):
        raise ValueError('expected positive wrap and step counts')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = nwrap if name in _HISTORY else nwrap * steps
        cx.fields[name] = cx.temp(rows, prod(_TAIL.get(name, ())))
    emit(cx, steps)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError('capstan slots exceed SBUF capacity')

    @nki.jit
    def kernel(direction, axis, radius, winding, friction, length, rest_length, stiffness, slip):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (direction, axis, radius, winding, friction, length, rest_length, stiffness, slip)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], input_names=_INPUTS)


def _pack(direction, axis, radius, winding, friction, length, rest_length, stiffness, slip=0, *, steps=1):
    if type(steps) is not int or steps < 1:
        raise ValueError('expected a positive step count')
    if direction.dtype != np.float32 or direction.ndim < 3 or direction.shape[-2:] != (2, 3):
        raise ValueError('expected float32 directions (nenv, ..., 2, 3)')
    shape = direction.shape[:-2]
    if steps != 1 and (len(shape) < 2 or shape[1] != steps):
        raise ValueError('expected time axis immediately after environment')
    history = shape if steps == 1 else (shape[0], *shape[2:])
    inputs = []
    values = (direction, axis, radius, winding, friction, length, rest_length, stiffness, slip)
    for name, value in zip(BINDING.reads, values, strict=True):
        base = history if name in _HISTORY else shape
        field = np.broadcast_to(np.asarray(value, np.float32), base + _TAIL.get(name, ()))
        if not np.isfinite(field).all():
            raise ValueError('expected finite capstan inputs')
        inputs.append(field)
    _, _, radius, winding, friction, length, rest_length, stiffness, _ = inputs
    if any(value <= 0 for value in radius.flat) or any(abs(value) != 1 for value in winding.flat):
        raise ValueError('invalid radius, winding or friction')
    if any(value < 0 for array in (length, rest_length, friction) for value in array.flat):
        raise ValueError('expected nonnegative lengths and friction')
    if any(value <= 0 for value in stiffness.flat):
        raise ValueError('expected positive stiffness')
    outputs = [np.empty(shape + _TAIL.get(name, ()), bool if name in _MASKS else np.float32) for name in BINDING.writes]
    return _Data(shape[0], np.float32, *inputs, *outputs)


def run(direction, axis, radius, winding, friction, length, rest_length, stiffness, slip=0, *, steps=1):
    """Simulate the capstan wrap. For steps > 1, axis 1 is time except on the two initial history fields."""
    data = _pack(direction, axis, radius, winding, friction, length, rest_length, stiffness, slip, steps=steps)
    if direction.size:
        data = build(prod(direction.shape[1:-2]) // steps, steps=steps).simulate(data)
    if any(value < 0 for value in data.rest_length.flat):
        raise ValueError('insufficient material on the paying side for capstan equilibrium')
    return CableCapstan(*(getattr(data, name) for name in BINDING.writes))
