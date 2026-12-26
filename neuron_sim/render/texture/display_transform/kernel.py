"""Runtime camera exposure, Reinhard mapping and sRGB image output."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives import prim_recip
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('display_transform', ('linear_rgb', 'exposure', 'valid'),
                  ('exposed', 'mapped', 'encoded', 'alpha', 'rgba8'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_MAX = float(np.finfo(np.float32).max)


class DisplaySpec(NamedTuple):
    cameras: int
    pixels: int


class DisplayTransform(NamedTuple):
    exposed: np.ndarray
    mapped: np.ndarray
    encoded: np.ndarray
    alpha: np.ndarray
    rgba8: np.ndarray | None


def bind(linear_rgb, exposure, valid):
    shape = valid.shape
    if len(shape) < 2 or linear_rgb.shape != (*shape, 3) or exposure.shape not in (shape[1:2], shape[:2]):
        raise ValueError('expected (E,C,...,3) RGB, (C,) or (E,C) gains and (E,C,...) validity')
    if linear_rgb.dtype != np.float32 or exposure.dtype != np.float32 or valid.dtype != np.bool_:
        raise TypeError('expected float32 RGB and gains and boolean validity')
    data = _Data(shape[0], np.float32, linear_rgb, np.broadcast_to(exposure, shape[:2]), valid,
                 *(np.empty_like(linear_rgb) for _ in range(3)), np.empty(shape, np.float32),
                 np.empty((*shape, 4), np.uint8))
    return DisplaySpec(shape[1], prod(shape[2:])), data


def _finite(cx, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('lt', exponent, exponent, _MAX)
    return exponent


def _expose(cx, model):
    fields = cx.fields
    rgb, alpha, exposed = fields['linear_rgb'], fields['alpha'], fields['exposed']
    finite = _finite(cx, rgb)
    cx.issue('min_cols', alpha, finite)
    cx.release(finite)
    cx.issue('mul', alpha, alpha, fields['valid'])
    gains = fields['exposure']
    ok = _finite(cx, gains)
    positive = cx.binary('ge', gains, 0.)
    gain = cx.select(positive, gains, 0.)
    cx.release(positive)
    positive = cx.binary('ge', rgb, 0.)
    cx.issue('fill', exposed, exposed, 0.)
    cx.issue('copy_if', exposed, rgb, positive)
    cx.release(positive)
    for camera in range(model.cameras):
        mask = alpha.rows(camera * model.pixels, model.pixels)
        cx.issue('mul_rows', mask, mask, ok.rows(camera, 1))
        for channel in range(3):
            component = exposed.rows(camera * model.pixels, model.pixels).cols(channel)
            cx.issue('mul_rows', component, component, gain.rows(camera, 1))
    cx.release(ok)
    cx.release(gain)
    overflow = cx.binary('ge', exposed, _MAX)
    limit = cx.binary('fill', exposed, _MAX)
    cx.issue('copy_if', exposed, limit, overflow)
    cx.release(limit)
    cx.release(overflow)
    invalid = cx.binary('lt', alpha, 1.)
    zero = cx.binary('fill', alpha, 0.)
    for channel in range(3):
        cx.issue('copy_if', exposed.cols(channel), zero, invalid)
    cx.release(zero)
    cx.release(invalid)


def _encode(cx, exposed, mapped, encoded):
    high = cx.binary('ge', exposed, 2.**24)
    denominator = cx.binary('offset', exposed, 1.)
    inverse = prim_recip.emit_recip(cx, denominator, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)
    cx.release(denominator)
    cx.issue('mul', mapped, exposed, inverse)
    cx.release(inverse)
    one = cx.binary('fill', mapped, 1.)
    cx.issue('copy_if', mapped, one, high)
    cx.release(high)
    low = cx.binary('le', mapped, .0031308)
    exponent = cx.binary('fill', mapped, 1 / 2.4)
    cx.ops.append(('power', encoded.ref(), mapped.ref(), exponent.ref()))
    cx.instructions['GpSimd'] += 1
    cx.release(exponent)
    cx.issue('scale', encoded, encoded, 1.055)
    cx.issue('offset', encoded, encoded, -.055)
    linear = cx.binary('scale', mapped, 12.92)
    cx.issue('copy_if', encoded, linear, low)
    cx.release(linear)
    cx.release(low)
    above = cx.binary('ge', encoded, 1.)
    cx.issue('copy_if', encoded, one, above)
    cx.release(above)
    cx.release(one)


def emit(cx, model, constants=()):
    """Emit resident fields; lower the stream with execute_ops."""
    _expose(cx, model)
    fields = cx.fields
    encoded, image = fields['encoded'], fields['rgba8']
    _encode(cx, fields['exposed'], fields['mapped'], encoded)
    scaled = cx.binary('scale', encoded, 255.)
    color = image.cols(0, 3)
    cx.issue('copy', color, scaled)
    nearest = cx.binary('copy', color)
    cx.issue('sub', scaled, scaled, nearest)
    cx.issue('ge', scaled, scaled, .5)
    cx.issue('add', color, nearest, scaled)
    cx.release(scaled)
    cx.release(nearest)
    cx.issue('scale', image.cols(3), fields['alpha'], 255.)


def execute_ops(slots, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        if name == 'power':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.power, engine=nisa.engine.gpsimd)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(model, G=1):
    cx = _conv.Context(G)
    rows = model.cameras * model.pixels
    for name in BINDING.reads + BINDING.writes:
        width = {'exposure': 1, 'valid': 1, 'alpha': 1, 'rgba8': 4}.get(name, 3)
        dtype = nl.int32 if name in ('valid', 'rgba8') else nl.float32
        cx.fields[name] = cx.temp(model.cameras if name == 'exposure' else rows, width, dtype)
    emit(cx, model)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 8

    @nki.jit
    def kernel(linear_rgb, exposure, valid):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((linear_rgb, exposure, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm) for index in range(3, 8)]
        for index in range(5):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 3])
        return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:3], (np.float32, np.float32, np.int32))


def display_transform(linear_rgb, exposure, valid, *, quantize=False):
    model, data = bind(linear_rgb, exposure, valid)
    if valid.size:
        data = build(model).simulate(data)
    return DisplayTransform(data.exposed, data.mapped, data.encoded, data.alpha, data.rgba8 if quantize else None)
