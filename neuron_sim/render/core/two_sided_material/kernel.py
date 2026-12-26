"""Standalone thin-surface shading, with runtime material and light ports."""

from collections import namedtuple
from math import cos, prod, radians
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3, emit_scale_add
from neuron_sim.render.core.lighting_diffuse.kernel import _DIRECTIONAL, _POINT, _SPOT, _clamp, _execute
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

TwoSidedMaterial = namedtuple('TwoSidedMaterial', 'rgb reflected transmitted tangent bitangent world_normal '
                             'applied back_facing valid')
BINDING = Binding('two_sided_material', ('surface', 'masks', 'ambient', 'lights', 'active', 'visibility'),
                  TwoSidedMaterial._fields)


def _select(cx, mask, yes, no=0.):
    result = cx.binary('copy', no) if isinstance(no, _conv.Tile) else cx.binary('fill', yes, no)
    for col in range(yes.shape[1]):
        cx.issue('copy_if', result.cols(col), yes.cols(col), mask)
    return result


def _positive(cx, value, threshold=0.):
    limit = cx.binary('fill', value, threshold)
    result = cx.binary('greater', value, limit)
    cx.release(limit)
    return result


def _inverse(cx, value):
    positive = _positive(cx, value)
    inverse = emit_recip_or(cx, value, positive, 0., seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    cx.release(positive)
    return inverse


def _unit(cx, vector, *, distance=False):
    squared = emit_dot3(cx, vector, vector)
    positive = _positive(cx, squared)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    result = _scale(cx, inverse, vector)
    if distance:
        cx.issue('mul', squared, squared, inverse)
    else:
        cx.release(squared)
    _release(cx, positive, safe, inverse)
    return (result, squared) if distance else result


def _direction(cx, vector, enabled, *, normalize=True):
    """Clear unusable lanes in enabled, scaling directions before squaring."""
    magnitude = cx.binary('mask_bits', vector, 0x7fffffff)
    finite = cx.binary('le', magnitude, float(np.finfo(np.float32).max))
    good = cx.temp(vector.shape[0], 1)
    cx.issue('min_cols', good, finite)
    cx.issue('mul', enabled, enabled, good)
    clean = _select(cx, enabled, vector)
    cx.issue('mask_bits', magnitude, clean, 0x7fffffff)
    cx.issue('neg', magnitude, magnitude)
    cx.issue('min_cols', good, magnitude)
    cx.issue('neg', good, good)
    nonzero = _positive(cx, good)
    cx.issue('mul', enabled, enabled, nonzero)
    if not normalize:
        _release(cx, magnitude, finite, good, nonzero)
        return clean
    maximum = cx.select(enabled, good, 1.)
    inverse = _inverse(cx, maximum)
    scaled = _scale(cx, inverse, clean)
    _release(cx, magnitude, finite, good, nonzero, maximum, inverse, clean)
    result = _unit(cx, scaled)
    cx.release(scaled)
    return result


def _frame(cx):
    surface, masks = cx.fields['surface'], cx.fields['masks']
    hit = cx.binary('copy', masks.cols(0))
    double = cx.binary('copy', masks.cols(1))
    normal = _direction(cx, surface.cols(3, 3), hit)
    eye = _direction(cx, surface.cols(10, 3), hit)
    facing = emit_dot3(cx, normal, eye)
    reverse = cx.binary('lt', facing, 0.)
    front = cx.binary('ge', facing, 0.)
    cx.issue('copy_if', front, double, reverse)
    cx.issue('mul', hit, hit, front)
    cx.issue('mul', reverse, reverse, hit)
    flipped = cx.binary('neg', normal)
    oriented = _select(cx, reverse, flipped, normal)
    axis = _select(cx, hit, oriented)
    _release(cx, normal, flipped, oriented, facing, front)
    side = _select(cx, reverse, surface.cols(24, 11), surface.cols(13, 11))
    samples = cx.binary('copy', masks.cols(2, 2))
    sampled = cx.select(reverse, samples.cols(1), samples.cols(0))
    cx.release(samples)
    applied = cx.binary('mul', hit, sampled)
    sign = surface.cols(9)
    magnitude = cx.binary('abs', sign)
    delta = cx.binary('offset', magnitude, -1.)
    cx.issue('abs', delta, delta)
    cx.issue('le', delta, delta, 0.)
    cx.issue('mul', applied, applied, delta)
    _release(cx, sampled, magnitude, delta)
    source = _direction(cx, surface.cols(6, 3), applied)
    cross = emit_cross(cx, axis, source)
    squared = emit_dot3(cx, cross, cross)
    usable = _positive(cx, squared, 2.**-46)
    cx.issue('mul', applied, applied, usable)
    _release(cx, source, squared, usable)
    local = cx.binary('scale', side.cols(8, 3), 2.)
    cx.issue('offset', local, local, -1.)
    decoded = _direction(cx, local, applied, normalize=False)
    masked = _select(cx, applied, cross)
    perpendicular = _unit(cx, masked)
    projected = emit_cross(cx, perpendicular, axis)
    tangent = _unit(cx, projected)
    handed = cx.select(applied, sign, 0.)
    bitangent = _scale(cx, handed, perpendicular)
    _release(cx, local, cross, masked, perpendicular, projected, handed)
    first = _scale(cx, decoded.cols(0), tangent)
    second = emit_scale_add(cx, first, decoded.cols(1), bitangent)
    mapped = emit_scale_add(cx, second, decoded.cols(2), axis)
    unit = _unit(cx, mapped)
    world = _select(cx, applied, unit, axis)
    _release(cx, first, second, mapped, unit, axis, decoded)
    return (tangent, bitangent, world, applied, reverse, hit), side, double, eye


def _power(cx, cosine, exponent):
    _clamp(cx, cosine, 'max', 0.)
    _clamp(cx, cosine, 'min', 1.)
    result = cx.temp(*cosine.shape)
    cx.ops.append(('power', result.ref(), cosine.ref(), exponent.ref()))
    cx.instructions['GpSimd'] += 1
    return result


def _incident(cx, light, kind, cutoff, weight):
    direction = light.cols(3, 3)
    if kind == _DIRECTIONAL:
        return cx.binary('neg', direction)
    delta = cx.binary('sub', light.cols(0, 3), cx.fields['surface'].cols(0, 3))
    toward, distance = _unit(cx, delta, distance=True)
    divisor = cx.binary('mul', distance, light.cols(14))
    cx.issue('add', divisor, divisor, light.cols(13))
    cx.issue('mul', divisor, divisor, distance)
    cx.issue('add', divisor, divisor, light.cols(12))
    inverse = _inverse(cx, divisor)
    cx.issue('mul', weight, weight, inverse)
    _release(cx, delta, distance, divisor, inverse)
    if kind == _SPOT and cutoff != 180:
        cosine = emit_dot3(cx, toward, direction)
        cx.issue('neg', cosine, cosine)
        inside = cx.binary('ge', cosine, 0. if cutoff == 90 else cos(radians(cutoff)))
        cone = _power(cx, cosine, light.cols(15))
        cx.issue('mul', weight, weight, inside)
        cx.issue('mul', weight, weight, cone)
        _release(cx, cosine, inside, cone)
    return toward


def _accumulate(cx, light, toward, weight, eye, world, side, power, reflected, transmitted):
    cosine = emit_dot3(cx, world, toward)
    opposite = cx.binary('neg', cosine)
    _clamp(cx, opposite, 'max', 0.)
    _clamp(cx, cosine, 'max', 0.)
    total = cx.binary('add', eye, toward)
    half, length = _unit(cx, total, distance=True)
    angle = emit_dot3(cx, world, half)
    gloss = _power(cx, angle, power)
    lit = _positive(cx, cosine)
    defined = _positive(cx, length)
    cx.issue('mul', lit, lit, defined)
    cx.issue('mul', gloss, gloss, side.cols(6))
    highlight = cx.select(lit, gloss, 0.)
    _release(cx, total, half, length, angle, gloss, lit, defined)
    diffuse = cx.binary('mul', side.cols(0, 3), light.cols(6, 3))
    direct = _scale(cx, cosine, diffuse)
    combined = emit_scale_add(cx, direct, highlight, light.cols(9, 3))
    through = cx.binary('mul', side.cols(3, 3), light.cols(6, 3))
    rear = _scale(cx, opposite, through)
    for target, value in ((reflected, combined), (transmitted, rear)):
        contribution = _scale(cx, weight, value)
        cx.issue('add', target, target, contribution)
        cx.release(contribution)
    _release(cx, cosine, opposite, highlight, diffuse, direct, combined, through, rear)


def emit(cx, model):
    """Shade resident rows; reuse the same incident vector for both lobes."""
    frame, side, double, eye = _frame(cx)
    world, hit = frame[2], frame[-1]
    reflected = cx.binary('mul_rows', side.cols(0, 3), cx.fields['ambient'])
    transmitted = cx.binary('fill', reflected, 0.)
    power = cx.binary('scale', side.cols(7), 128.)
    view = _unit(cx, eye)
    rows = hit.shape[0]
    ones = cx.temp(rows, 16)
    cx.issue('fill', ones, ones, 1.)
    for index, kind in enumerate(model.light_type):
        if kind not in (_DIRECTIONAL, _POINT, _SPOT):
            raise NotImplementedError(f'unsupported light_type: {kind}')
        cutoffs = getattr(model, 'light_cutoff', None)
        cutoff = 45. if cutoffs is None else float(cutoffs[index])
        switch = cx.binary('copy', cx.fields['active'].rows(index, 1))
        active = cx.binary('mul_rows', ones.cols(0), switch)
        source = cx.binary('mul_rows', ones, cx.fields['lights'].rows(index, 1))
        light = _select(cx, active, source)
        weight = cx.select(active, cx.fields['visibility'].cols(index), 0.)
        _release(cx, switch, source)
        toward = _incident(cx, light, kind, cutoff, weight)
        _accumulate(cx, light, toward, weight, view, world, side, power, reflected, transmitted)
        _release(cx, light, active, weight, toward)
    cx.issue('mul', double, double, hit)
    reflection = _select(cx, hit, reflected)
    transmission = _select(cx, double, transmitted)
    rgb = cx.binary('add', reflection, transmission)
    _release(cx, side, double, eye, view, power, ones, reflected, transmitted)
    return rgb, reflection, transmission, *frame


class MaterialKernel(_conv.Kernel):
    def simulate(self, data):
        shape = data.masks.shape[:-1]
        result = TwoSidedMaterial(*(np.empty(shape + (3,), np.float32) for _ in range(6)),
                                  *(np.empty(shape, bool) for _ in range(3)))
        batch = 128 * self.G
        if data.masks.size:
            for index, args in enumerate(self.batches(data)):
                for target, output in zip(result, self.simulate_batch(*args), strict=True):
                    chunk = target[index * batch:(index + 1) * batch]
                    chunk[:] = output.reshape(batch, *target.shape[1:])[:len(chunk)]
        return result


def build(m, G=1, *, rows=1):
    """Specialize surface count, lamp kinds and spot cutoffs, not a frame's values."""
    cx = _conv.Context(G)
    count = max(1, len(m.light_type))
    sizes = ((rows, 35), (rows, 4), (1, 3), (count, 16), (count, 1), (rows, count))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in ('masks', 'active') else nl.float32)
    results = emit(cx, m)
    targets = tuple(tile.slot for tile in results[:6])
    bits = []
    for tile in results[6:]:
        output = cx.temp(rows, 1, nl.int32)
        cx.issue('copy', output, tile)
        bits.append(output.slot)
    targets += tuple(bits)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(surface, masks, ambient, lights, active, visibility):
        args = (surface, masks, ambient, lights, active, visibility)
        slots = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num in range(len(args)):
            nisa.dma_copy(dst=slots[num], src=args[num])
        _execute(slots, ops)
        outputs = tuple(nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm) for slot in targets)
        for num, slot in enumerate(targets):
            nisa.dma_copy(dst=outputs[num], src=slots[slot])
        return outputs

    cx.instructions['DMA'] = len(sizes) + len(targets)
    dtypes = (np.float32, np.int32, np.float32, np.float32, np.int32, np.float32)
    return MaterialKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                          kernel, shapes[:len(sizes)], dtypes, BINDING.reads, BINDING.writes)


def pack(position, normal, tangent, handedness, view, valid, two_sided, front, back, visibility, *, ambient,
         light_xpos, light_xdir, light_type, light_active, light_diffuse, light_specular,
         light_attenuation=None, light_cutoff=None, light_exponent=None):
    """Group reference-interface inputs by row axis and physical dtype, reserving one slot for an empty light list."""
    shape, count = valid.shape, len(light_type)
    nenv = len(valid)
    double = np.asarray(two_sided)
    if double.shape not in ((), shape) or visibility.shape != (*shape, count):
        raise ValueError('invalid two_sided or visibility shape')
    if any(field.shape != (count,) for field in (light_type, light_active, light_cutoff, light_exponent)
           if field is not None) or ambient.shape != (3,):
        raise ValueError('expected scalar fields per light and one ambient RGB')
    if any(field.shape != (count, 3) for field in (light_diffuse, light_specular, light_attenuation)
           if field is not None) or any(field.shape != (nenv, count, 3) for field in (light_xpos, light_xdir)):
        raise ValueError('expected light vectors and world poses')
    masks = (valid, np.broadcast_to(double, shape), front.sampled, back.sampled)
    if any(mask.dtype != np.bool_ for mask in (*masks, light_active)):
        raise TypeError('expected boolean masks')
    if visibility.dtype not in (np.float32, np.bool_):
        raise TypeError('expected float32 or boolean visibility')
    fields = [position, normal, tangent, handedness[..., None], view]
    for side in (front, back):
        fields.extend((side.base_rgb, side.transmission_rgb, side.mat_specular[..., None],
                       side.mat_shininess[..., None], side.normal_rgb))
    if light_attenuation is None:
        light_attenuation = np.broadcast_to(np.array([1, 0, 0], np.float32), (count, 3))
    if light_exponent is None:
        light_exponent = np.full(count, 10, np.float32)
    shared = (light_diffuse, light_specular, light_attenuation, light_exponent[:, None])
    widths = (3, 3, 3, 1, 3) + (3, 3, 1, 1, 3) * 2
    if any(field.shape != (*shape, width) for field, width in zip(fields, widths, strict=True)):
        raise ValueError('invalid per-surface vector or coefficient shape')
    if any(value.dtype != np.float32 for value in (*fields, ambient, light_xpos, light_xdir, *shared, light_cutoff)
           if value is not None):
        raise TypeError('expected float32 material and light fields')
    lights = np.concatenate((light_xpos, light_xdir, *(np.broadcast_to(value, (nenv, *value.shape))
                                                      for value in shared)), axis=-1)
    if not count:
        lights = np.zeros((nenv, 1, 16), np.float32)
        light_active = np.zeros(1, bool)
        visibility = np.zeros((*shape, 1), np.float32)
    return SimpleNamespace(nenv=nenv, surface=np.concatenate(fields, axis=-1), masks=np.stack(masks, axis=-1),
                           ambient=np.broadcast_to(ambient, (nenv, 3)), lights=lights,
                           active=np.broadcast_to(light_active, (nenv, max(count, 1))), visibility=visibility)


def run(*args, G=1, **kwargs):
    """Simulate the float32 reference interface, preserving the logical surface axes."""
    data = pack(*args, **kwargs)
    model = SimpleNamespace(light_type=kwargs['light_type'], light_cutoff=kwargs.get('light_cutoff'))
    return build(model, G, rows=prod(data.masks.shape[1:-1]) or 1).simulate(data)


two_sided_material = run
