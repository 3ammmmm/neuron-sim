"""Runtime rectangular emitters and two-stage direct-light integration."""

from collections import namedtuple
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3, emit_scale_add
from neuron_sim.render.core.lighting_diffuse.kernel import _clamp, _execute
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, Model, Option, make_data_class

BINDING = Binding('area_lighting', (
    'pnt', 'normal', 'view', 'valid', 'base_rgb', 'mat_specular', 'mat_shininess', 'light_xpos',
    'light_u', 'light_v', 'light_diffuse', 'light_specular', 'pattern', 'visibility', 'light_valid',
), ('sample_pos', 'area_weight', 'incoming', 'surface_cos', 'emitter_cos', 'attenuation', 'per_light', 'rgb'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
AreaLighting = namedtuple('AreaLighting', BINDING.writes)


def bind(pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess, *, light_xpos, light_u, light_v,
         light_diffuse, light_specular, pattern, visibility, light_valid=True):
    """Attach tensor ports to a size-only model; no lighting is evaluated here."""
    shape = valid.shape
    if not shape or light_xpos.ndim != 3 or pattern.ndim != 2:
        raise ValueError('expected environment, light and sample axes')
    nenv, lights, samples = shape[0], light_xpos.shape[1], len(pattern)
    poses = (nenv, lights)
    rays = (*shape, lights, samples)
    colors = (light_diffuse, light_specular)
    vectors = (pnt, normal, view, base_rgb)
    geometry = (light_xpos, light_u, light_v)
    if (any(field.shape != (*shape, 3) for field in vectors) or mat_specular.shape != shape
            or mat_shininess.shape != shape or any(field.shape != (*poses, 3) for field in geometry)
            or any(field.shape != (lights, 3) for field in colors) or visibility.shape != rays
            or pattern.shape != (samples, 2) or any(not -1 <= value <= 1 for value in pattern.flat)):
        raise ValueError('inconsistent area lighting ports or invalid pattern')
    active = np.broadcast_to(light_valid, poses)
    fields = (*vectors, mat_specular, mat_shininess, *geometry, *colors, pattern)
    if valid.dtype != bool or active.dtype != bool or any(field.dtype != np.float32 for field in fields):
        raise TypeError('expected boolean masks and float32 lighting fields')
    model = Model(Option(), dict(rows=prod(shape[1:]), lights=lights, samples=samples), {}, {}, np.float32)
    shared = [np.broadcast_to(field, (nenv, *field.shape)) for field in (*colors, pattern)]
    outputs = [np.empty(dims, np.float32) for dims in (
        (*poses, samples, 3), (*poses, samples), (*rays, 3), rays, rays, rays, (*shape, lights, 3), (*shape, 3))]
    return model, _Data(nenv, np.float32, pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess,
                        *geometry, *shared, visibility.astype(np.float32, copy=False), active, *outputs)


def _lower(slots, ops):
    for op, dest, left, right in ops:
        if op in ('repeat', 'tile'):
            source = _conv._view(slots, left)
            axis = 3 if op == 'repeat' else 2
            expanded = source.expand_dim(axis).broadcast(axis, right)
            nisa.tensor_copy(dst=slots[dest[0]].reshape(expanded.shape), src=expanded, engine=nisa.vector_engine)
        elif op == 'sum_rgb':
            target = _conv._view(slots, dest)
            grouped = slots[left[0]].reshape((*target.shape[:3], right, 3))
            for channel in range(3):
                nisa.tensor_reduce(dst=target[:, :, :, channel:channel + 1], data=grouped[:, :, :, :, channel],
                                   op=nl.add, axis=(3,), engine=nisa.vector_engine)
        else:
            _execute(slots, ((op, dest, left, right),))


def _expand(cx, source, count, op='repeat', target=None):
    if target is None:
        target = cx.temp(source.shape[0] * count, source.shape[1])
    cx.ops.append((op, target.ref(), source.ref(), count))
    cx.instructions['Vector'] += 1
    return target


def _masked(cx, vector, mask):
    result = cx.temp(*vector.shape)
    cx.issue('fill', result, result, 0.)
    for channel in range(vector.shape[1]):
        cx.issue('copy_if', result.cols(channel), vector.cols(channel), mask)
    return result


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _norm(cx, vector):
    squared = emit_dot3(cx, vector, vector)
    positive = _positive(cx, squared)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    factor = cx.select(positive, inverse, 0.)
    _release(cx, inverse, positive)
    length = cx.binary('mul', squared, factor)
    cx.release(squared)
    return factor, length


def _unit(cx, vector):
    factor, length = _norm(cx, vector)
    unit = _scale(cx, factor, vector)
    cx.release(factor)
    return unit, length


def _cosine(cx, left, right):
    cosine = emit_dot3(cx, left, right)
    _clamp(cx, cosine, 'max', 0.)
    _clamp(cx, cosine, 'min', 1.)
    return cosine


def _samples(cx, model):
    fields = cx.fields
    center, axis_u, axis_v = (_masked(cx, fields[name], fields['light_valid'])
                              for name in ('light_xpos', 'light_u', 'light_v'))
    cross = emit_cross(cx, axis_u, axis_v)
    inverse, area = _norm(cx, cross)
    cx.issue('scale', area, area, 4. / model.samples)
    _expand(cx, area, model.samples, target=fields['area_weight'])
    cx.release(area)
    pattern = _expand(cx, fields['pattern'], model.lights, 'tile')
    position = _expand(cx, center, model.samples)
    cx.release(center)
    for index, axis in enumerate((axis_u, axis_v)):
        edge = _expand(cx, axis, model.samples)
        updated = emit_scale_add(cx, position, pattern.cols(index), edge)
        _release(cx, edge, axis, position)
        position = updated
    cx.release(pattern)
    cx.issue('copy', fields['sample_pos'], position)
    cx.release(position)
    return cross, inverse


def _emitter_cos(cx, model, cross, inverse, direction, inv_distance):
    """Project before normalization so coplanar rays retain exact cancellation."""
    def per_ray(tile):
        samples = _expand(cx, tile, model.samples)
        result = _expand(cx, samples, model.rows, 'tile')
        cx.release(samples)
        return result

    facing = per_ray(cross)
    cosine = emit_dot3(cx, facing, direction)
    cx.release(facing)
    scale = per_ray(inverse)
    cx.issue('mul', cosine, cosine, scale)
    cx.release(scale)
    cx.issue('mul', cosine, cosine, inv_distance)
    cx.issue('neg', cosine, cosine)
    _clamp(cx, cosine, 'max', 0.)
    _clamp(cx, cosine, 'min', 1.)
    return cosine


def _highlight(cx, count, normal, incoming):
    fields = cx.fields
    view = _masked(cx, fields['view'], fields['valid'])
    eye, length = _unit(cx, view)
    cx.release(view)
    defined = _positive(cx, length)
    cx.release(length)
    strength = cx.select(defined, fields['mat_specular'], 0.)
    cx.release(defined)
    total = _expand(cx, eye, count)
    cx.release(eye)
    cx.issue('add', total, total, incoming)
    halfway, length = _unit(cx, total)
    cx.release(total)
    defined = _positive(cx, length)
    cx.release(length)
    cosine = _cosine(cx, normal, halfway)
    cx.release(halfway)
    shininess = cx.select(fields['valid'], fields['mat_shininess'], 0.)
    cx.issue('scale', shininess, shininess, 128.)
    exponent = _expand(cx, shininess, count)
    cx.release(shininess)
    power = cx.temp(*cosine.shape)
    cx.ops.append(('power', power.ref(), cosine.ref(), exponent.ref()))
    cx.instructions['GpSimd'] += 1
    _release(cx, cosine, exponent)
    factor = _expand(cx, strength, count)
    cx.release(strength)
    cx.issue('mul', power, power, factor)
    cx.release(factor)
    result = cx.select(defined, power, 0.)
    _release(cx, defined, power)
    return result


def emit(cx, model, constants=()):
    """Flatten surface × light × pattern in C order, reducing only the two inner axes."""
    fields = cx.fields
    count = model.lights * model.samples
    if not count:
        for name in ('per_light', 'rgb'):
            if name in fields:
                cx.issue('fill', fields[name], fields[name], 0.)
        return
    cross, inverse = _samples(cx, model)
    if not model.rows:
        _release(cx, cross, inverse)
        return
    weight = _expand(cx, fields['area_weight'], model.rows, 'tile')
    enabled = _positive(cx, weight)
    valid = _expand(cx, fields['valid'], count)
    cx.issue('mul', enabled, enabled, valid)
    cx.release(valid)
    delta = _expand(cx, fields['sample_pos'], model.rows, 'tile')
    point = _expand(cx, fields['pnt'], count)
    cx.issue('sub', delta, delta, point)
    cx.release(point)
    direction = _masked(cx, delta, enabled)
    cx.release(delta)
    inv_distance, distance = _norm(cx, direction)
    emitter_cos = _emitter_cos(cx, model, cross, inverse, direction, inv_distance)
    _release(cx, cross, inverse)
    incoming = fields['incoming']
    for channel in range(3):
        cx.issue('mul', incoming.cols(channel), direction.cols(channel), inv_distance)
    _release(cx, inv_distance, direction)
    positive = _positive(cx, distance)
    cx.issue('mul', distance, distance, distance)
    attenuation = emit_recip_or(cx, distance, positive, 0.)
    _release(cx, distance, positive)
    cx.issue('copy', fields['attenuation'], attenuation)
    visible = cx.select(enabled, fields['visibility'], 0.)
    cx.release(enabled)
    cx.issue('mul', weight, weight, visible)
    cx.release(visible)
    cx.issue('mul', weight, weight, attenuation)
    cx.release(attenuation)
    surface = _masked(cx, fields['normal'], fields['valid'])
    unit, length = _unit(cx, surface)
    _release(cx, surface, length)
    normal = _expand(cx, unit, count)
    cx.release(unit)
    for name, cosine in (('emitter_cos', emitter_cos), ('surface_cos', _cosine(cx, normal, incoming))):
        cx.issue('copy', fields[name], cosine)
        cx.issue('mul', weight, weight, cosine)
        cx.release(cosine)
    gloss = _highlight(cx, count, normal, incoming)
    cx.release(normal)
    base = _expand(cx, fields['base_rgb'], count)
    diffuse, specular = (_expand(cx, fields[name], model.samples) for name in ('light_diffuse', 'light_specular'))
    response = _expand(cx, diffuse, model.rows, 'tile')
    radiation = _expand(cx, specular, model.rows, 'tile')
    _release(cx, diffuse, specular)
    cx.issue('mul', response, response, base)
    cx.release(base)
    color = emit_scale_add(cx, response, gloss, radiation)
    _release(cx, response, gloss, radiation)
    for channel in range(3):
        cx.issue('mul', color.cols(channel), color.cols(channel), weight)
    positive = _positive(cx, weight)
    cx.release(weight)
    contribution = _masked(cx, color, positive)
    _release(cx, color, positive)
    for target, source, size in ((fields['per_light'], contribution, model.samples),
                                 (fields['rgb'], fields['per_light'], model.lights)):
        cx.ops.append(('sum_rgb', target.ref(), source.ref(), size))
        cx.instructions['Vector'] += 3
    cx.release(contribution)


def build(model, G=1):
    cx = _conv.Context(G)
    rows, lights, samples = model.rows, model.lights, model.samples
    points = lights * samples
    rays = rows * points
    layout = (
        (rows, 3), (rows, 3), (rows, 3), (rows, 1), (rows, 3), (rows, 1), (rows, 1),
        *((lights, 3),) * 5, (samples, 2), (rays, 1), (lights, 1),
        (points, 3), (points, 1), (rays, 3), (rays, 1), (rays, 1), (rays, 1), (rows * lights, 3), (rows, 3),
    )
    for name, (size, width) in zip(BINDING.reads + BINDING.writes, layout, strict=True):
        if size:
            dtype = nl.int32 if name in ('valid', 'light_valid') else nl.float32
            cx.fields[name] = cx.temp(size, width, dtype)
    names = tuple(name for name in BINDING.reads if name in cx.fields)
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    emit(cx, model)
    targets = tuple(cx.fields[name].slot for name in outputs)
    inputs = len(names)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(names) + len(outputs)

    @nki.jit
    def kernel(pnt, normal=None, view=None, valid=None, base_rgb=None, mat_specular=None, mat_shininess=None,
               light_xpos=None, light_u=None, light_v=None, light_diffuse=None, light_specular=None, pattern=None,
               visibility=None, light_valid=None):
        args = (pnt, normal, view, valid, base_rgb, mat_specular, mat_shininess, light_xpos, light_u, light_v,
                light_diffuse, light_specular, pattern, visibility, light_valid)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _lower(slots, ops)
        results = tuple(nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm) for slot in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=slots[slot])
        return results

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:inputs], tuple(np.dtype(dtype) for dtype in types[:inputs]), names, outputs)


def area_lighting(*args, **kwargs):
    """Run the standalone float32 tensor interface in the NKI simulator."""
    model, data = bind(*args, **kwargs)
    if data.nenv and (model.rows or model.lights * model.samples):
        data, _ = _conv.run_segment(model, data, BINDING.segment)
    return AreaLighting(*(getattr(data, name) for name in BINDING.writes))
