"""Resident linear material lighting with runtime textures and per-light shadows."""

from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.render.core.lighting_diffuse.kernel import _DIRECTIONAL, _POINT, _SPOT, _clamp, _cone, _execute, _positional
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('material_lighting', ('position', 'normal', 'view', 'valid', 'base_rgb', 'mat_specular',
                                        'mat_shininess', 'texture_rgb', 'sampled', 'visibility', 'light_xpos',
                                        'light_xdir'), ('rgb', 'surface_valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


def bind(position, normal, view, valid, base_rgb, mat_specular, mat_shininess, texture_rgb, sampled, visibility,
         *, ambient, light_xpos, light_xdir, light_type, light_active, light_diffuse, light_specular,
         light_attenuation=None, light_cutoff=None, light_exponent=None):
    shape, count = valid.shape, len(light_type)
    vectors = (position, normal, view, base_rgb, texture_rgb)
    if not shape or any(value.shape != (*shape, 3) for value in vectors):
        raise ValueError('expected RGB or xyz per surface')
    if any(value.shape != shape for value in (mat_specular, mat_shininess, sampled)):
        raise ValueError('expected scalar material fields per surface')
    if visibility.shape != (*shape, count) or ambient.shape != (3,):
        raise ValueError('expected per-light visibility and ambient RGB')
    if any(value.shape != (shape[0], count, 3) for value in (light_xpos, light_xdir)):
        raise ValueError('expected light poses (E,L,3)')
    triples = (light_diffuse, light_specular, light_attenuation)
    scalars = (light_type, light_active, light_cutoff, light_exponent)
    if any(value.shape != (count, 3) for value in triples if value is not None) or any(
            value.shape != (count,) for value in scalars if value is not None):
        raise ValueError('inconsistent light parameters')
    if any(mask.dtype != np.bool_ for mask in (valid, sampled, light_active)):
        raise TypeError('expected boolean masks')
    floats = (*vectors, mat_specular, mat_shininess, ambient, light_xpos, light_xdir, *triples,
              light_cutoff, light_exponent)
    if any(value.dtype != np.float32 for value in floats if value is not None) or visibility.dtype not in (
            np.float32, np.bool_):
        raise TypeError('expected float32 fields and boolean or float32 visibility')
    model = SimpleNamespace(rows=prod(shape[1:]), ambient=ambient, light_type=light_type, light_active=light_active,
                            light_diffuse=light_diffuse, light_specular=light_specular,
                            light_attenuation=light_attenuation, light_cutoff=light_cutoff,
                            light_exponent=light_exponent)
    data = _Data(shape[0], np.float32, position, normal, view, valid, base_rgb, mat_specular, mat_shininess,
                 texture_rgb, sampled, visibility, light_xpos, light_xdir,
                 np.empty_like(base_rgb), np.empty_like(valid))
    return model, data


def _unit(cx, vector, zero):
    squared = emit_dot3(cx, vector, vector)
    positive = cx.binary('greater', squared, zero)
    safe = cx.select(positive, squared, 1.)
    cx.release(squared)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    unit = cx.temp(*vector.shape)
    cx.issue('fill', unit, unit, 0.)
    for axis in range(3):
        component = cx.binary('mul', vector.cols(axis), inverse)
        cx.issue('copy_if', unit.cols(axis), component, positive)
        cx.release(component)
    cx.release(inverse)
    return unit, positive


def _incident(cx, model, index, ones):
    fields = cx.fields
    kind = model.light_type[index]
    weight = cx.binary('copy', fields['visibility'].cols(index))
    if kind == _DIRECTIONAL:
        toward = cx.binary('mul_rows', ones, fields['light_xdir'].rows(index, 1))
        cx.issue('neg', toward, toward)
        return toward, weight
    source = cx.binary('mul_rows', ones, fields['light_xpos'].rows(index, 1))
    attenuation = model.light_attenuation
    toward, falloff = _positional(cx, source, None if attenuation is None else attenuation[index])
    cx.release(source)
    if falloff is not None:
        cx.issue('mul', weight, weight, falloff)
        cx.release(falloff)
    if kind == _SPOT:
        cutoff = 45. if model.light_cutoff is None else float(model.light_cutoff[index])
        if cutoff != 180:
            exponent = 10. if model.light_exponent is None else float(model.light_exponent[index])
            axis = cx.binary('mul_rows', ones, fields['light_xdir'].rows(index, 1))
            cone = _cone(cx, toward, axis, cutoff, exponent)
            cx.issue('mul', weight, weight, cone)
            cx.release(cone)
            cx.release(axis)
    return toward, weight


def _highlight(cx, eye, eye_ok, toward, lambert, power, zero):
    summed = cx.binary('add', eye, toward)
    half, enabled = _unit(cx, summed, zero)
    cx.release(summed)
    cosine = emit_dot3(cx, cx.fields['normal'], half)
    cx.release(half)
    _clamp(cx, cosine, 'max', 0.)
    _clamp(cx, cosine, 'min', 1.)
    factor = cx.temp(*cosine.shape)
    cx.ops.append(('power', factor.ref(), cosine.ref(), power.ref()))
    cx.instructions['GpSimd'] += 1
    cx.release(cosine)
    cx.issue('mul', factor, factor, cx.fields['mat_specular'])
    front = cx.binary('greater', lambert, zero)
    cx.issue('mul', enabled, enabled, front)
    cx.issue('mul', enabled, enabled, eye_ok)
    cx.release(front)
    shine = cx.select(enabled, factor, 0.)
    cx.release(enabled)
    cx.release(factor)
    return shine


def emit(cx, model, constants=()):
    fields = cx.fields
    rgb = fields['rgb']
    cx.issue('copy', fields['surface_valid'], fields['valid'])
    albedo = cx.binary('fill', rgb, 1.)
    total = cx.temp(*rgb.shape)
    for channel, ambient in enumerate(model.ambient):
        color = albedo.cols(channel)
        cx.issue('copy_if', color, fields['texture_rgb'].cols(channel), fields['sampled'])
        cx.issue('mul', color, color, fields['base_rgb'].cols(channel))
        cx.issue('scale', total.cols(channel), color, float(ambient))
    if any(model.light_active):
        ones = cx.binary('fill', rgb, 1.)
        zero = cx.binary('fill', rgb.cols(0), 0.)
        eye, eye_ok = _unit(cx, fields['view'], zero)
        power = cx.binary('scale', fields['mat_shininess'], 128.)
        for index, active in enumerate(model.light_active):
            if not active:
                continue
            toward, weight = _incident(cx, model, index, ones)
            lambert = emit_dot3(cx, fields['normal'], toward)
            _clamp(cx, lambert, 'max', 0.)
            shine = _highlight(cx, eye, eye_ok, toward, lambert, power, zero)
            cx.release(toward)
            for channel, diffuse in enumerate(model.light_diffuse[index]):
                direct = rgb.cols(channel)
                cx.issue('scale', direct, albedo.cols(channel), float(diffuse))
                cx.issue('mul', direct, direct, lambert)
                spec = cx.binary('scale', shine, float(model.light_specular[index, channel]))
                cx.issue('add', direct, direct, spec)
                cx.release(spec)
                cx.issue('mul', direct, direct, weight)
            cx.issue('add', total, total, rgb)
            for tile in (lambert, shine, weight):
                cx.release(tile)
        for tile in (ones, zero, eye, eye_ok, power):
            cx.release(tile)
    cx.release(albedo)
    cx.issue('fill', rgb, rgb, 0.)
    for channel in range(3):
        cx.issue('copy_if', rgb.cols(channel), total.cols(channel), fields['valid'])
    cx.release(total)


def build(model, G=1):
    for kind in model.light_type:
        if kind not in (_DIRECTIONAL, _POINT, _SPOT):
            raise NotImplementedError(f'unsupported light_type: {kind}')
    cx = _conv.Context(G)
    lights = len(model.light_type)
    names = BINDING.reads if lights else BINDING.reads[:-3]
    for name in names + BINDING.writes:
        if name in ('valid', 'sampled', 'surface_valid'):
            tile = cx.temp(model.rows, 1, nl.int32)
        elif name in ('light_xpos', 'light_xdir'):
            tile = cx.temp(lights, 3)
        else:
            widths = {'visibility': lights, 'mat_specular': 1, 'mat_shininess': 1}
            tile = cx.temp(model.rows, widths.get(name, 3))
        cx.fields[name] = tile
    emit(cx, model)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(names)
    cx.instructions['DMA'] = inputs + 2

    @nki.jit
    def kernel(position, normal, view, valid, base_rgb, mat_specular, mat_shininess, texture_rgb, sampled,
               visibility=None, light_xpos=None, light_xdir=None):
        args = (position, normal, view, valid, base_rgb, mat_specular, mat_shininess, texture_rgb, sampled,
                visibility, light_xpos, light_xdir)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, ops)
        rgb = nl.ndarray(shapes[inputs], nl.float32, buffer=nl.shared_hbm)
        bits = nl.ndarray(shapes[inputs + 1], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=rgb, src=slots[inputs])
        nisa.dma_copy(dst=bits, src=slots[inputs + 1])
        return rgb, bits

    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:inputs], tuple(np.dtype(dtype) for dtype in types[:inputs]), names)


def material_lighting(*args, G=1, **kwargs):
    model, data = bind(*args, **kwargs)
    if data.valid.size:
        data = build(model, G).simulate(data)
    return data.rgb, data.surface_valid
