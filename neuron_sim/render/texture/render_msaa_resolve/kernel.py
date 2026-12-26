"""Resolve linear sample buffers with one masked record update per slot."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class MsaaResolve(NamedTuple):
    linear_rgb: np.ndarray
    coverage: np.ndarray
    depth: np.ndarray
    geomid: np.ndarray
    matid: np.ndarray
    valid: np.ndarray


class ResolveSpec(NamedTuple):
    pixels: int
    samples: int


BINDING = Binding('render_msaa_resolve', ('sample_rgb', 'covered', 'sample_depth', 'sample_geomid',
                                          'sample_matid', 'background'), MsaaResolve._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def bind(linear_rgb, covered, depth, geomid, matid, background):
    shape = depth.shape
    if depth.ndim < 3 or any(field.shape != shape for field in (covered, geomid, matid)):
        raise ValueError('expected matching (E,C,...,S) sample buffers')
    if linear_rgb.shape != (*shape, 3):
        raise ValueError('expected RGB per sample')
    if any(field.dtype != np.float32 for field in (linear_rgb, depth, background)):
        raise TypeError('expected float32 RGB, depth and background')
    if covered.dtype != np.bool_ or any(ids.dtype.kind != 'i' for ids in (geomid, matid)):
        raise TypeError('expected boolean coverage and signed IDs')
    for ids in (geomid, matid):
        if ids.itemsize > 4 and ids.size and (ids.max() > 2147483647 or ids.min() < -2147483648):
            raise ValueError('IDs must fit the int32 device layout')
    pixels = shape[:-1]
    if background.shape in ((3,), (shape[1], 3), (*shape[:2], 3)):
        background = np.broadcast_to(background, (*shape[:2], 3)).reshape(*shape[:2], *(1 for _ in pixels[2:]), 3)
    elif background.shape != (*pixels, 3):
        raise ValueError('expected global, camera, view or pixel background')
    if not np.isfinite(background).all():
        raise ValueError('background must be finite')
    sky = np.broadcast_to(background, (*pixels, 3))
    data = _Data(shape[0], np.float32, linear_rgb, covered, depth, geomid, matid, sky, np.empty_like(sky),
                 np.empty(pixels, np.float32), np.empty(pixels, np.float32), np.empty(pixels, geomid.dtype),
                 np.empty(pixels, matid.dtype), np.empty(pixels, bool))
    return ResolveSpec(prod(pixels[1:]), shape[-1]), data


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'finite':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op=nl.is_finite)
        elif op in ('id_less', 'equal'):
            integer = op == 'id_less'
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.less if integer else nl.equal,
                               engine=nisa.engine.gpsimd if integer else nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def emit(cx, spec):
    pixels, samples = spec
    fields = cx.fields
    color, count, best, geometry, material, valid = (fields[name] for name in BINDING.writes)
    sky = fields['background']
    for tile in (best, geometry, material):
        cx.issue('fill', tile, tile, -1)
    cx.issue('fill', count, count, 0.)
    if not samples:
        cx.issue('copy', color, sky)
        cx.issue('fill', valid, valid, 0)
        return

    cx.issue('fill', color, color, 0.)
    active, check, take, tied = (cx.temp(pixels, 1) for _ in range(4))
    smaller = cx.temp(pixels, 1, nl.int32)
    for slot in range(samples):
        depth, geomid, matid = (fields[name].cols(slot) for name in BINDING.reads[2:5])
        rgb = fields['sample_rgb'].cols(3 * slot, 3)
        cx.issue('copy', active, fields['covered'].cols(slot))
        for value in (depth, rgb.cols(0), rgb.cols(1), rgb.cols(2)):
            cx.ops.append(('finite', check.ref(), value.ref(), None))
            cx.instructions['Scalar'] += 1
            cx.issue('mul', active, active, check)
        cx.issue('fill', check, check, 0.)
        cx.issue('greater', check, depth, check)
        cx.issue('mul', active, active, check)
        for ids in (geomid, matid):
            cx.issue('ge', check, ids, 0)
            cx.issue('mul', active, active, check)

        cx.issue('greater', take, best, depth)
        cx.ops.append(('equal', tied.ref(), depth.ref(), best.ref()))
        cx.instructions['Vector'] += 1
        cx.ops.append(('id_less', smaller.ref(), geomid.ref(), geometry.ref()))
        cx.instructions['GpSimd'] += 1
        cx.issue('mul', tied, tied, smaller)
        cx.issue('add', take, take, tied)
        cx.issue('lt', check, count, 1.)
        cx.issue('add', take, take, check)
        cx.issue('mul', take, take, active)
        for output, source in ((best, depth), (geometry, geomid), (material, matid)):
            cx.issue('copy_if', output, source, take)
        cx.issue('add', count, count, active)
        for channel in range(3):
            cx.issue('copy', check, sky.cols(channel))
            cx.issue('copy_if', check, rgb.cols(channel), active)
            cx.issue('add', color.cols(channel), color.cols(channel), check)

    cx.issue('ge', valid, count, 1.)
    cx.issue('lt', check, count, 1.)
    cx.issue('ge', active, count, float(samples))
    cx.issue('scale', count, count, 1. / samples)
    cx.issue('copy_if', count, active, active)
    cx.issue('scale', color, color, 1. / samples)
    for channel in range(3):
        cx.issue('copy_if', color.cols(channel), sky.cols(channel), check)
    for tile in (active, check, take, tied, smaller):
        cx.release(tile)


def build(m: ResolveSpec, G=1) -> _conv.Kernel:
    pixels, samples = m
    if pixels < 1 or samples < 0:
        raise ValueError('expected positive pixel count and nonnegative sample count')
    cx = _conv.Context(G)
    reads = BINDING.reads if samples else ('background',)
    widths = (3 * samples, samples, samples, samples, samples, 3) if samples else (3,)
    floats = {'sample_rgb', 'sample_depth', 'background', 'linear_rgb', 'coverage', 'depth'}
    for name, width in zip(reads + BINDING.writes, widths + (3, 1, 1, 1, 1, 1), strict=True):
        cx.fields[name] = cx.temp(pixels, width, nl.float32 if name in floats else nl.int32)
    cx.instructions['DMA'] = len(cx.fields)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    offset = len(reads)

    def launch(inputs):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(offset):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
                   for index in range(offset, offset + 6)]
        for index in range(6):
            nisa.dma_copy(dst=outputs[index], src=slots[offset + index])
        return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4], outputs[5]

    @nki.jit
    def kernel(rgb, covered, depth, geomid, matid, background):
        return launch((rgb, covered, depth, geomid, matid, background))

    @nki.jit
    def empty(background):
        return launch((background,))

    types = tuple(np.float32 if name in floats else np.int32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel if samples else empty, shapes[:offset], types, input_names=reads)


def render_msaa_resolve(linear_rgb, covered, depth, geomid, matid, background):
    spec, data = bind(linear_rgb, covered, depth, geomid, matid, background)
    if data.valid.size:
        data = build(spec).simulate(data)
    return MsaaResolve(*(getattr(data, name) for name in BINDING.writes))
