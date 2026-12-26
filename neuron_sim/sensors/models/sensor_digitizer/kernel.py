"""Runtime float32 digitization of independent sensor channels."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('sensor_digitizer',
                  ('observation', 'history', 'bounds', 'levels', 'hysteresis', 'missing', 'reset'),
                  ('value', 'code', 'saturated', 'missing', 'next_history'))


class DigitizerResult(NamedTuple):
    value: np.ndarray
    code: np.ndarray
    saturated: np.ndarray
    missing: np.ndarray
    next_history: np.ndarray


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def emit(cx, model, constants):
    fields = cx.fields
    sample = fields['observation']
    lower, upper = fields['bounds'].cols(0), fields['bounds'].cols(1)
    margin = fields['hysteresis']
    magnitude = cx.binary('abs', sample)
    valid = cx.binary('lt', magnitude, float('inf'))
    cx.release(magnitude)
    zero = cx.binary('fill', sample, 0.)
    cx.issue('copy_if', valid, zero, fields['missing'])
    absent = cx.binary('lt', valid, 0.5)
    cx.issue('copy', fields['absent'], absent)
    clipped = cx.select(valid, sample, lower)
    below = cx.binary('greater', lower, clipped)
    above = cx.binary('greater', clipped, upper)
    cx.issue('copy_if', clipped, lower, below)
    cx.issue('copy_if', clipped, upper, above)
    cx.issue('add', fields['saturated'], below, above)
    cx.release(below)
    cx.release(above)

    last = cx.binary('copy', fields['levels'])
    cx.issue('offset', last, last, -1.)
    span = cx.binary('sub', upper, lower)
    step = emit_div(cx, span, last, seed=_vector_recip, steps=0)
    cx.release(span)
    offset = cx.binary('sub', clipped, lower)
    position = emit_div(cx, offset, step, seed=_vector_recip, steps=0)
    cx.release(offset)
    inside = cx.binary('greater', upper, clipped)
    cx.release(clipped)
    under = cx.binary('greater', last, position)
    cx.issue('mul', inside, inside, under)
    cx.release(under)
    bounded = cx.select(inside, position, last)
    cx.release(inside)
    cx.release(position)

    rounded = cx.binary('offset', bounded, 2.**23)
    cx.issue('offset', rounded, rounded, -2.**23)
    remainder = cx.binary('sub', bounded, rounded)
    tie = cx.binary('ge', remainder, 0.5)
    cx.issue('add', rounded, rounded, tie)
    cx.release(remainder)
    cx.release(tie)
    previous = cx.binary('copy', fields['history'])
    empty = cx.binary('fill', sample, -1.)
    cx.issue('copy_if', previous, empty, fields['reset'])
    distance = cx.binary('sub', bounded, previous)
    cx.release(bounded)
    excess = cx.binary('abs', distance)
    cx.release(distance)
    cx.issue('offset', excess, excess, -0.5)
    outside = cx.binary('greater', excess, margin)
    cx.release(excess)
    hold = cx.binary('greater', margin, zero)
    cx.issue('copy_if', hold, zero, outside)
    initialized = cx.binary('ge', previous, 0.)
    cx.issue('mul', hold, hold, initialized)
    cx.issue('copy_if', rounded, previous, hold)
    for tile in (outside, hold, initialized):
        cx.release(tile)

    interior = cx.binary('greater', last, rounded)
    product = cx.select(interior, rounded, 0.)
    cx.issue('mul', product, product, step)
    cx.issue('add', product, product, lower)
    value = cx.select(interior, product, upper)
    first = cx.binary('le', rounded, 0.)
    cx.issue('copy_if', value, lower, first)
    cx.issue('fill', fields['value'], fields['value'], float('nan'))
    cx.issue('copy_if', fields['value'], value, valid)
    cx.issue('copy_if', previous, rounded, valid)
    cx.issue('copy_if', rounded, empty, absent)
    cx.issue('copy', fields['code'], rounded)
    cx.issue('copy', fields['next_history'], previous)
    for tile in (valid, absent, zero, last, step, rounded, previous, empty, interior, product, value, first):
        cx.release(tile)


def build(m, G=1):
    """Specialize only the channel count and environments per partition."""
    if type(m) is not int or m < 1:
        raise ValueError('expected a positive channel count')
    cx = _conv.Context(G)
    outputs = ('value', 'code', 'saturated', 'absent', 'next_history')
    real = ('observation', 'bounds', 'hysteresis', 'value')
    for name in (*BINDING.reads, *outputs):
        cx.fields[name] = cx.temp(m, 2 if name == 'bounds' else 1, nl.float32 if name in real else nl.int32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output_slots = tuple(cx.fields[name].slot for name in outputs)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def digitize(observation, history, bounds, levels, hysteresis, missing, reset):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((observation, history, bounds, levels, hysteresis, missing, reset)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in output_slots:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    inputs = tuple(np.float32 if name in real else np.int32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        digitize, shapes[:len(inputs)], inputs)


def run(kernel, observation, history, bounds, levels, hysteresis, missing, reset, *, launch=None):
    """Pack raw frame inputs, launch each batch and restore logical dtypes."""
    observation, history, levels, missing, reset = map(np.asarray, (observation, history, levels, missing, reset))
    bounds, hysteresis = np.asarray(bounds, np.float32), np.asarray(hysteresis, np.float32)
    channels = kernel.shapes[0][2]
    if observation.ndim != 2 or observation.shape[1] != channels or observation.dtype != np.float32:
        raise ValueError('expected a float32 frame matching the kernel')
    nenv = len(observation)
    if levels.shape != (channels,) or levels.dtype.kind not in 'iu' or ((levels < 2) | (levels > 2**23)).any():
        raise ValueError('invalid channel levels')
    if history.shape != observation.shape or history.dtype.kind != 'i' or ((history < -1) | (history >= levels)).any():
        raise ValueError('invalid history')
    if missing.shape != observation.shape or missing.dtype != bool or reset.shape != (nenv,) or reset.dtype != bool:
        raise ValueError('expected boolean missing and reset masks')
    if hysteresis.shape != (channels,) or not ((0 <= hysteresis) & (hysteresis < 0.5)).all():
        raise ValueError('invalid hysteresis')
    if bounds.shape != (channels, 2) or not np.isfinite(bounds).all():
        raise ValueError('expected finite channel bounds')
    span = bounds[:, 1].astype(np.float64) - bounds[:, 0]
    if ((span >= 2.**128 - 2.**103) | (span <= (levels - 1) * 2.**-150)).any():
        raise ValueError('invalid channel spacing')
    data = SimpleNamespace(nenv=nenv, observation=observation, history=history, missing=missing,
                           bounds=np.broadcast_to(bounds, (nenv, channels, 2)),
                           levels=np.broadcast_to(levels, history.shape),
                           hysteresis=np.broadcast_to(hysteresis, history.shape),
                           reset=np.broadcast_to(reset[:, None], history.shape))
    execute = kernel.simulate_batch if launch is None else launch
    chunks = [execute(*args) for args in kernel.batches(data)]
    types = (np.float32, np.int64, bool, bool, np.int64)
    return DigitizerResult(*(np.concatenate([part[index] for part in chunks]).reshape(-1, channels)[:nenv].astype(dtype)
                             if chunks else np.empty(history.shape, dtype) for index, dtype in enumerate(types)))


def sensor_digitizer(observation, history, bounds, levels, hysteresis, missing, reset):
    observation = np.asarray(observation)
    if observation.ndim != 2:
        raise ValueError('expected a two-dimensional frame')
    return run(build(observation.shape[1]), observation, history, bounds, levels, hysteresis, missing, reset)
