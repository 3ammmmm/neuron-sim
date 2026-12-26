"""Batched float32 depth measurements from dynamic calibration and samples."""

from math import prod
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding


class DepthMeasurement(NamedTuple):
    depth: np.ndarray
    valid: np.ndarray
    input_valid: np.ndarray
    invalid: np.ndarray
    dropped: np.ndarray
    clipped_near: np.ndarray
    clipped_far: np.ndarray


BINDING = Binding('depth_measurement_randomization',
                  ('depth', 'valid', 'bounds', 'noise_base', 'noise_slope', 'drop_probability',
                   'levels', 'noise_sample', 'drop_sample'), DepthMeasurement._fields)
_PIXEL = ('depth', 'valid', 'noise_sample', 'drop_sample')


def emit(cx, model=None, constants=()):
    fields, op = cx.fields, cx.binary
    depth = fields['depth']
    ones = op('fill', depth, 1.)

    def expand(value):
        return op('mul_rows', ones, value)

    def inverse(value):
        return prim_recip.emit_recip(cx, value, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)

    def integer(value):
        result = cx.temp(*value.shape, nl.int32)
        cx.issue('copy', result, value)
        return result

    positive = op('greater', depth, op('fill', depth, 0.))
    finite_positive = op('mul', positive, op('le', depth, float(np.finfo(np.float32).max)))
    eligible = op('mul', finite_positive, op('copy', fields['valid']))
    invalid = op('sub', ones, eligible)
    reject = op('greater', expand(fields['drop_probability']), fields['drop_sample'])
    dropped = op('mul', eligible, reject)
    measured = op('sub', eligible, dropped)
    distance = cx.select(measured, depth, 0.)
    sample = cx.select(measured, fields['noise_sample'], 0.)
    scale = op('add', expand(fields['noise_base']), op('mul_rows', distance, fields['noise_slope']))
    noisy = op('add', distance, op('mul', scale, sample))

    low, high = fields['bounds'].rows(0, 1), fields['bounds'].rows(1, 1)
    near, far = expand(low), expand(high)
    below, above = op('greater', near, noisy), op('greater', noisy, far)
    clipped = cx.select(above, far, cx.select(below, near, noisy))
    last = op('offset', op('copy', fields['levels']), -1.)
    step = op('mul', op('sub', high, low), inverse(last))
    position = op('mul_rows', op('sub', clipped, near), inverse(step))
    nearest = op('copy', integer(position))
    half_down = op('ge', op('sub', position, nearest), .5)
    code = op('add', nearest, half_down)
    interior = op('mul', op('greater', expand(last), code), op('greater', far, clipped))
    reading = cx.select(interior, op('add', near, op('mul_rows', code, step)), far)
    outputs = (cx.select(measured, reading, -1.), integer(measured), fields['valid'], integer(invalid),
               integer(dropped), integer(op('mul', measured, below)), integer(op('mul', measured, above)))
    cx.fields.update(zip(BINDING.writes, outputs, strict=True))
    return outputs


def build(m=None, G=1, *, pixels=1):
    if m is not None:
        return m.cache((__name__, G, pixels), lambda: build(G=G, pixels=pixels))
    if type(pixels) is not int or pixels < 1:
        raise ValueError('expected a positive pixel count')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = pixels if name in _PIXEL else (2 if name == 'bounds' else 1)
        cx.fields[name] = cx.temp(rows, 1, nl.int32 if name in ('valid', 'levels') else nl.float32)
    targets = tuple(tile.slot for tile in emit(cx))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(depth, valid, bounds, noise_base, noise_slope, drop_probability, levels, noise_sample, drop_sample):
        args = (depth, valid, bounds, noise_base, noise_slope, drop_probability, levels, noise_sample, drop_sample)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        outputs = tuple(nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm) for slot in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=slots[slot])
        return outputs

    dtypes = tuple(np.int32 if name in ('valid', 'levels') else np.float32 for name in BINDING.reads)
    cx.instructions['DMA'] = len(dtypes) + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(dtypes)], dtypes)


def depth_measurement_randomization(depth, valid, bounds, noise_base, noise_slope, drop_probability,
                                    levels, noise_sample, drop_sample, *, G=1, launch=None):
    """Run independent pixel tiles, preserving all trailing frame axes."""
    depth, valid, noise_sample, drop_sample = map(np.asarray, (depth, valid, noise_sample, drop_sample))
    if depth.ndim < 1 or depth.dtype != np.float32 or valid.shape != depth.shape or valid.dtype != np.bool_:
        raise ValueError('expected batched float32 depth and matching boolean mask')
    for sample in (noise_sample, drop_sample):
        if sample.shape != depth.shape or sample.dtype != np.float32 or not np.isfinite(sample).all():
            raise ValueError('expected matching finite float32 samples')
    if ((drop_sample < 0) | (drop_sample >= 1)).any():
        raise ValueError('drop samples must be in [0, 1)')
    nenv, pixels = len(depth), prod(depth.shape[1:])
    bounds, levels = np.asarray(bounds, np.float32), np.asarray(levels)
    if bounds.shape != (nenv, 2) or not np.isfinite(bounds).all() or (
            (bounds[:, 0] < 0) | (bounds[:, 0] >= bounds[:, 1])).any():
        raise ValueError('expected finite 0 <= near < far')
    if levels.shape != (nenv,) or levels.dtype.kind not in 'iu' or ((levels < 2) | (levels > 2**23)).any():
        raise ValueError('invalid level counts')
    if ((bounds[:, 1] - bounds[:, 0]) / (levels.astype(np.float32) - 1) == 0).any():
        raise ValueError('distance step underflow')
    data = SimpleNamespace(nenv=nenv, levels=levels, bounds=bounds)
    for name, value in zip(BINDING.reads[3:6], (noise_base, noise_slope, drop_probability), strict=True):
        field = np.asarray(value, np.float32)
        if field.shape != (nenv,) or not (np.isfinite(field) & (field >= 0)).all():
            raise ValueError(f'invalid {name}')
        setattr(data, name, field)
    if (data.drop_probability > 1).any():
        raise ValueError('drop probability must not exceed one')
    result = DepthMeasurement(*(np.empty(depth.shape, np.float32 if name == 'depth' else bool)
                                for name in BINDING.writes))
    if not depth.size:
        return result
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    width = max(1, 512 // G)
    frames = (depth, valid, noise_sample, drop_sample)
    leaves = {}
    for first in range(0, pixels, width):
        count = min(width, pixels - first)
        if count not in leaves:
            leaves[count] = build(G=G, pixels=count)
        leaf = leaves[count]
        for name, frame in zip(_PIXEL, frames, strict=True):
            setattr(data, name, frame.reshape(nenv, pixels)[:, first:first + count])
        for batch, args in enumerate(leaf.batches(data)):
            outputs = leaf.simulate_batch(*args) if launch is None else launch(leaf, *args)
            start = batch * 128 * G
            rows = min(128 * G, nenv - start)
            for target, output in zip(result, outputs, strict=True):
                target.reshape(nenv, pixels)[start:start + rows, first:first + count] = output.reshape(-1, count)[:rows]
    return result
