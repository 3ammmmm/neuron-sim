"""Runtime-bound tangent frames and tangent-space normal mapping on trn2."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3, emit_scale_add
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.types import Binding, make_data_class


class NormalTextureFrame(NamedTuple):
    tangent: np.ndarray
    bitangent: np.ndarray
    world_normal: np.ndarray
    applied: np.ndarray


BINDING = Binding('normal_texture_frame',
                  ('tri_vert', 'tri_uv', 'normal', 'valid', 'texture_rgb', 'sampled', 'enabled'),
                  (*NormalTextureFrame._fields, 'handedness', 'bad_env'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


def bind(tri_vert, tri_uv, normal, valid, texture_rgb, sampled, enabled=True):
    """Only the number of surfaces per environment is static."""
    shape = valid.shape
    enabled = np.asarray(enabled)
    if not shape or sampled.shape != shape or enabled.shape not in ((), shape):
        raise ValueError('expected matching surface masks')
    if any(mask.dtype != np.bool_ for mask in (valid, sampled, enabled)):
        raise TypeError('expected boolean masks')
    for value, tail in ((tri_vert, (3, 3)), (tri_uv, (3, 2)), (normal, (3,)), (texture_rgb, (3,))):
        if value.shape != shape + tail:
            raise ValueError('inconsistent surface geometry or sample shape')
        if value.dtype != np.float32:
            raise TypeError('expected float32 inputs')
    vectors = [np.empty_like(normal) for _ in range(3)]
    return prod(shape[1:]), _Data(shape[0], np.float32, tri_vert, tri_uv, normal, valid, texture_rgb, sampled,
                                  np.broadcast_to(enabled, shape), *vectors, np.empty(shape, bool),
                                  np.empty(shape, np.int32), np.empty(shape[0], bool))


def _minimum(cx, values):
    result = cx.temp(values.shape[0], 1)
    cx.issue('min_cols', result, values)
    return result


def _maximum_abs(cx, values):
    negative = cx.binary('abs', values)
    cx.issue('neg', negative, negative)
    result = _minimum(cx, negative)
    cx.release(negative)
    cx.issue('neg', result, result)
    return result


def _scaled(cx, values):
    maximum = _maximum_abs(cx, values)
    tiny = cx.binary('lt', maximum, 2.**-126)
    up = cx.binary('fill', maximum, 2.**24)
    factor = cx.select(tiny, up, 1.)
    _release(cx, tiny, up)
    numerator = _scale(cx, factor, values)
    cx.issue('mul', maximum, maximum, factor)
    cx.release(factor)
    positive = cx.binary('ge', maximum, 2.**-149)
    inverse = emit_recip_or(cx, maximum, positive, 1., seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)
    result = _scale(cx, inverse, numerator)
    _release(cx, maximum, positive, inverse, numerator)
    return result


def _unit(cx, vector):
    scaled = _scaled(cx, vector)
    square = emit_dot3(cx, scaled, scaled)
    positive = cx.binary('ge', square, 2.**-149)
    safe = cx.select(positive, square, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, arg: ctx.binary('rsqrt_exact', arg), steps=0)
    result = _scale(cx, inverse, scaled)
    _release(cx, scaled, square, positive, safe, inverse)
    return result


def _masked(cx, dest, source, mask, fallback=0.):
    if isinstance(fallback, float):
        cx.issue('fill', dest, dest, fallback)
    else:
        cx.issue('copy', dest, fallback)
    for col in range(source.shape[1]):
        cx.issue('copy_if', dest.cols(col), source.cols(col), mask)


def _edges(cx, vertices, active):
    width = vertices.shape[1] // 3
    clean = cx.temp(*vertices.shape)
    _masked(cx, clean, vertices, active)
    edges = cx.temp(vertices.shape[0], 2 * width)
    for index in range(2):
        cx.issue('sub', edges.cols(index * width, width), clean.cols((index + 1) * width, width), clean.cols(0, width))
    scaled = _scaled(cx, edges)
    _release(cx, clean, edges)
    return scaled


def _orientation(cx, value, active):
    magnitude = cx.binary('abs', value)
    epsilon = cx.binary('fill', value, float(np.finfo(np.float32).eps))
    usable = cx.binary('greater', magnitude, epsilon)
    cx.issue('mul', active, active, usable)
    negative = cx.binary('lt', value, 0.)
    sign = cx.binary('scale', negative, -2.)
    cx.issue('offset', sign, sign, 1.)
    _release(cx, magnitude, epsilon, usable, negative)
    return sign


def emit(cx):
    fields = cx.fields
    finite = cx.binary('fill', fields['valid'], 1.)
    for name in ('normal', 'tri_vert', 'tri_uv', 'texture_rgb'):
        exponent = cx.binary('mask_bits', fields[name], 0x7f800000)
        flags = cx.binary('lt', exponent, float('inf'))
        ok = _minimum(cx, flags)
        cx.issue('mul', finite, finite, ok)
        if name == 'normal':
            surface = cx.binary('mul', ok, fields['valid'])
        _release(cx, exponent, flags, ok)
    active = cx.binary('mul', finite, fields['valid'])
    for name in ('enabled', 'sampled'):
        cx.issue('mul', active, active, fields[name])
    cx.issue('lt', fields['bad'], finite, 1.)
    cx.release(finite)
    clean = cx.temp(*fields['normal'].shape)
    _masked(cx, clean, fields['normal'], surface)
    geometric = _unit(cx, clean)
    _release(cx, clean, surface)

    edges = _edges(cx, fields['tri_vert'], active)
    delta = _edges(cx, fields['tri_uv'], active)
    first, second = edges.cols(0, 3), edges.cols(3, 3)
    left, right = _scaled(cx, first), _scaled(cx, second)
    face = emit_cross(cx, left, right)
    area = emit_dot3(cx, face, geometric)
    area_sign = _orientation(cx, area, active)
    _release(cx, left, right, face, area)
    uv1, uv2 = _scaled(cx, delta.cols(0, 2)), _scaled(cx, delta.cols(2, 2))
    det = cx.binary('mul', uv1.cols(0), uv2.cols(1))
    other = cx.binary('mul', uv2.cols(0), uv1.cols(1))
    cx.issue('sub', det, det, other)
    det_sign = _orientation(cx, det, active)
    _release(cx, uv1, uv2, det, other)
    hand = cx.binary('mul', area_sign, det_sign)
    along = _scale(cx, delta.cols(3), first)
    term = _scale(cx, delta.cols(1), second)
    cx.issue('sub', along, along, term)
    signed = _scale(cx, det_sign, along)
    _release(cx, edges, delta, area_sign, det_sign, along, term)
    cross = emit_cross(cx, geometric, signed)
    perpendicular = _unit(cx, cross)
    _release(cx, signed, cross)
    projected = emit_cross(cx, perpendicular, geometric)
    tangent = _unit(cx, projected)
    bitangent = _scale(cx, hand, perpendicular)
    _release(cx, perpendicular, projected)

    local = cx.temp(*tangent.shape)
    _masked(cx, local, fields['texture_rgb'], active, 0.5)
    cx.issue('scale', local, local, 2.)
    cx.issue('offset', local, local, -1.)
    largest = _maximum_abs(cx, local)
    applied = cx.binary('ge', largest, 2.**-149)
    _release(cx, active, largest)
    red = _scale(cx, local.cols(0), tangent)
    planar = emit_scale_add(cx, red, local.cols(1), bitangent)
    world = emit_scale_add(cx, planar, local.cols(2), geometric)
    _release(cx, red, planar, local)
    mapped = _unit(cx, world)
    _masked(cx, fields['tangent'], tangent, applied)
    _masked(cx, fields['bitangent'], bitangent, applied)
    _masked(cx, fields['world_normal'], mapped, applied, geometric)
    signed_hand = cx.binary('mul', applied, hand)
    cx.issue('copy', fields['handedness'], signed_hand)
    cx.issue('copy', fields['applied'], applied)
    _release(cx, geometric, tangent, bitangent, world, mapped, hand, signed_hand, applied)


def build(rows=1, G=1):
    if type(rows) is not int or rows < 1:
        raise ValueError('expected a positive number of surfaces')
    cx = Context(G)
    for name, width in zip(BINDING.reads, (9, 6, 3, 1, 3, 1, 1), strict=True):
        cx.fields[name] = cx.temp(rows, width)
    for name in ('tangent', 'bitangent', 'world_normal'):
        cx.fields[name] = cx.temp(rows, 3)
    for name in ('applied', 'handedness', 'bad'):
        cx.fields[name] = cx.temp(rows, 1, nl.int32)
    bad_env = cx.temp(1, 1, nl.int32).slot
    bad = cx.fields['bad'].slot
    output_slots = tuple(cx.fields[name].slot for name in BINDING.writes[:-1]) + (bad_env,)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(BINDING.reads) + len(BINDING.writes)
    cx.instructions['Vector'] += 1

    @nki.jit
    def kernel(tri_vert, tri_uv, normal, valid, texture_rgb, sampled, enabled):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, source in enumerate((tri_vert, tri_uv, normal, valid, texture_rgb, sampled, enabled)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        nisa.tensor_reduce(dst=slots[bad_env], data=slots[bad], axis=(2, 3), op=nl.max, engine=nisa.vector_engine)
        outputs = []
        for index in output_slots:
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, shapes[:7])


def normal_texture_frame(tri_vert, tri_uv, normal, valid, texture_rgb, sampled, enabled=True):
    rows, data = bind(tri_vert, tri_uv, normal, valid, texture_rgb, sampled, enabled)
    if valid.size:
        data = build(rows).simulate(data)
    return NormalTextureFrame(data.tangent, data.bitangent, data.world_normal, data.applied)
