# Copyright 2011-2022 Blender Foundation
# Adapted from https://projects.blender.org/blender/cycles; upstream terms apply to the original portions.
# Upstream files: intern/cycles/kernel/closure/bsdf_diffuse.h, intern/cycles/kernel/closure/bsdf_microfacet.h,
#   intern/cycles/kernel/closure/bsdf_principled_diffuse.h, intern/cycles/kernel/closure/bsdf.h.
# Changes: NKI tile emission batched over ray lanes, mirroring the NumPy forms of the reference role; a reduced
#   principled surface (Lambert diffuse, isotropic GGX reflection with visible-normal sampling and height-correlated
#   masking, smooth dielectric glass, isotropic GGX rough dielectric glass) mixed by fixed lobe weights and sampled
#   with one-sample MIS over the lobes; two-sided reflection; no radiance scaling by eta^2.
# Note on the dielectric specular layer: as in the reference role, its Fresnel term is the exact dielectric Fresnel
#   of the index whose normal reflectance is f0 = 0.08 specular (zero when specular is 0), not Schlick(f0).
# Note on the diffuse lobe: as in the reference role, it is weighted by 1 - F_s(cos_o), the light the specular
#   layer lets through at the outgoing angle, in place of the directional albedo tables of the upstream surface.
# Note on rough glass: as in the reference role, the microfacet dielectric with the exact Fresnel of the sampled
#   microfacet, the height-correlated masking term and the adjoint transmission term; reflection or refraction is
#   chosen by the lobe uniform rescaled inside the glass interval.
"""Surface scattering of the path tracer as NKI kernels (devices "simulator" and "trainium").

``evaluate`` and ``sample`` take the same arguments and return the same results as the reference role. One lane
holds one ray: rays of all environments are flattened into rows and packed 128 lanes by ``G`` per launch, and
every launch goes through ``Kernel.simulate_batch`` (the NKI simulator, or a standalone launch on a NeuronCore
that uploads the inputs and downloads the outputs). All surface math runs in the kernel, on the Vector and
Scalar engines, with the shared emitters of ``pathtrace_math``. The host only validates, packs, zeroes the
inputs and outputs of invalid lanes and turns the 0/1 flags into booleans.

Material rows have ``len(MATERIAL)`` columns, as in the reference role. Lanes whose inputs are all zero give
finite outputs, and every lane mask is applied with a select. Kernels take float32 only.
"""

from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.render.pathtrace.pathtrace_bsdf.reference import _SPECULAR, _inputs
from neuron_sim.render.pathtrace.pathtrace_bsdf.static import ALPHA_MIN, EVALUATE, SAMPLE, BsdfSample, BsdfValue
from neuron_sim.render.pathtrace.pathtrace_math.kernel import (
    PathWork, emit_cosine_hemisphere, emit_dot, emit_fresnel_dielectric, emit_ggx_d, emit_ggx_g1, emit_ggx_g2,
    emit_ggx_sample_visible, emit_luminance, emit_normalize, emit_reflect, emit_refract, emit_schlick, emit_to_local,
    emit_to_world, execute_ops)
from neuron_sim.render.pathtrace.pathtrace_scene.static import MATERIAL
from neuron_sim.runtime import conv

_BUILT = {}
# Every intermediate is one float32 per lane and group; 32 groups keep the live tiles far below the SBUF capacity.
_LARGEST_G = 32
_WIDTHS = {'material': len(MATERIAL), 'normal': 3, 'wo': 3, 'wi': 3, 'u': 4,
           'value': 3, 'pdf': 1, 'weight': 3, 'delta': 1, 'transmit': 1}
_BINDINGS = {'evaluate': EVALUATE, 'sample': SAMPLE}
_FLAGS = ('delta', 'transmit')


def _flatten(value):
    """Every tile in a nest of tuples, lists and dicts, in order."""
    if isinstance(value, dict):
        return [tile for part in value.values() for tile in _flatten(part)]
    if isinstance(value, (tuple, list)):
        return [tile for part in value for tile in _flatten(part)]
    return [value]


class _Phases:
    """Runs emission steps, each with its own ``PathWork``; a step's results live until ``release``.

    Every intermediate of a step is released when the step ends, so the live tiles stay few.
    """

    def __init__(self, cx):
        self.cx = cx
        self.tiles = []

    def run(self, step, *args):
        work = PathWork(self.cx)
        result = step(work, *args)
        outputs = _flatten(result)
        kept = set(work.temps)
        for tile in outputs:
            if tile in kept and tile not in self.tiles:
                self.tiles.append(tile)
        work.finish(*outputs)
        return result

    def release(self):
        for tile in self.tiles:
            self.cx.release(tile)
        self.tiles.clear()


def _columns(tile):
    return tuple(tile.cols(column) for column in range(tile.shape[1]))


def _not(work, mask):
    """Logical not of a 0/1 mask."""
    return work.op('lt', mask, 0.5)


def _positive(work, value):
    """1 where ``value > 0``, else 0 (also 0 for NaN, as the reference's ``value > 0``)."""
    return work.op('gt', value, 0.)


def _one_minus(work, value):
    return work.op('offset', work.op('neg', value), 1.)


def _safe(work, mask, value):
    """``value`` where ``mask`` holds, else 1."""
    return work.select(mask, value, 1.)


def _dielectric(work, cos, lobes):
    """Fresnel reflectance of the dielectric specular layer, 0 where ``f0`` is 0."""
    reflectance, _ = emit_fresnel_dielectric(work, cos, lobes['eta_s'])
    return work.op('mul', reflectance, lobes['has_layer'])


def _lobes(work, material, normal, wo):
    """Lobe weights, the two-sided frame and the normalised lobe probabilities of every lane."""
    base = material[:3]
    metallic, roughness, specular, transmission, ior = material[3:8]
    glass_roughness = material[MATERIAL.index('transmission_roughness')]
    cos_no = emit_dot(work, normal, wo)
    front = work.op('ge', cos_no, 0.)
    sign = work.op('offset', work.op('scale', front, 2.), -1.)
    lobes = {
        'base': base,
        'front': front,
        'normal': tuple(work.op('mul', sign, part) for part in normal),
        'cos_o': work.op('mul', sign, cos_no),
        'k_m': metallic,
        'alpha': work.maximum(work.op('mul', roughness, roughness), ALPHA_MIN),
        'ior': _safe(work, _positive(work, ior), ior),
        'rough': _positive(work, glass_roughness),
        'alpha_t': work.maximum(work.op('mul', glass_roughness, glass_roughness), ALPHA_MIN),
    }
    lobes['eta'] = work.select(front, work.recip(lobes['ior']), lobes['ior'])
    rest = _one_minus(work, metallic)
    lobes['k_t'] = work.op('mul', rest, transmission)
    lobes['k_d'] = work.op('mul', rest, _one_minus(work, transmission))
    f0 = work.op('scale', specular, _SPECULAR)
    lobes['has_layer'] = _positive(work, f0)
    root = work.sqrt(f0)
    lobes['eta_s'] = work.div(_one_minus(work, root), work.op('offset', root, 1.))

    lum = emit_luminance(work, base)
    reflected = _dielectric(work, lobes['cos_o'], lobes)
    lobes['k_diffuse'] = work.op('mul', lobes['k_d'], _one_minus(work, reflected))
    p_diffuse = work.op('mul', lobes['k_diffuse'], lum)
    layer = work.op('mul', lobes['k_d'], reflected)
    metal = emit_schlick(work, base, lobes['cos_o'])
    p_glossy = emit_luminance(work, tuple(work.op('add', work.op('mul', metallic, part), layer) for part in metal))
    p_glass = work.op('mul', lobes['k_t'], lum)
    total = work.op('add', work.op('add', p_diffuse, p_glossy), p_glass)
    usable = work.op('mul', _positive(work, total), _positive(work, lobes['cos_o']))
    inverse = work.recip(_safe(work, usable, total))
    lobes['usable'] = usable
    for name, raw in (('p_diffuse', p_diffuse), ('p_glossy', p_glossy), ('p_glass', p_glass)):
        lobes[name] = work.select(usable, work.op('mul', raw, inverse), 0.)
    return lobes


def _reflection(work, lobes, wo, wi):
    """``(value 3-tuple, pdf)`` of the diffuse and glossy lobes for ``wi``, as the reference ``_reflection``."""
    normal, usable, alpha = lobes['normal'], lobes['usable'], lobes['alpha']
    cos_i = emit_dot(work, normal, wi)
    above = work.op('mul', usable, _positive(work, cos_i))
    cos_o = _safe(work, usable, lobes['cos_o'])
    cos_i = _safe(work, above, cos_i)
    half = emit_normalize(work, tuple(work.op('add', a, b) for a, b in zip(wo, wi, strict=True)))
    cos_h = emit_dot(work, normal, half)
    cos_oh = emit_dot(work, wo, half)
    distribution = emit_ggx_d(work, cos_h, alpha)
    quarter = work.recip(work.op('scale', cos_o, 4.))
    glossy = work.op('mul', work.op('mul', distribution, emit_ggx_g2(work, cos_o, cos_i, alpha)), quarter)
    layer = work.op('mul', lobes['k_d'], _dielectric(work, cos_oh, lobes))
    metal = emit_schlick(work, lobes['base'], cos_oh)
    diffuse = work.op('scale', work.op('mul', lobes['k_diffuse'], cos_i), 1. / pi)
    value = []
    for part, colour in zip(metal, lobes['base'], strict=True):
        specular = work.op('mul', work.op('add', work.op('mul', lobes['k_m'], part), layer), glossy)
        total = work.op('add', specular, work.op('mul', diffuse, colour))
        value.append(work.select(above, total, 0.))
    pdf_diffuse = work.op('mul', lobes['p_diffuse'], work.op('scale', cos_i, 1. / pi))
    pdf_glossy = work.op('mul', work.op('mul', lobes['p_glossy'], emit_ggx_g1(work, cos_o, alpha)),
                         work.op('mul', distribution, quarter))
    pdf = work.select(above, work.op('add', pdf_diffuse, pdf_glossy), 0.)
    return tuple(value), pdf


def _rough_glass(work, lobes, wo, wi):
    """``(value 3-tuple, pdf)`` of the rough glass lobe for ``wi`` on either side, as the reference ``_rough_glass``.

    Zero on lanes without rough glass and on pairs that do not see the microfacet from their own side.
    """
    normal, eta, alpha = lobes['normal'], lobes['eta'], lobes['alpha_t']
    cos_i = emit_dot(work, normal, wi)
    below = work.op('lt', cos_i, 0.)
    raw = tuple(work.select(below, work.op('add', work.op('mul', eta, a), b), work.op('add', a, b))
                for a, b in zip(wo, wi, strict=True))
    half = emit_normalize(work, raw)
    cos_h = emit_dot(work, normal, half)
    sign = work.op('offset', work.op('scale', work.op('ge', cos_h, 0.), 2.), -1.)
    half = tuple(work.op('mul', sign, part) for part in half)
    cos_h = work.op('mul', sign, cos_h)
    cos_oh = emit_dot(work, wo, half)
    cos_ih = emit_dot(work, wi, half)
    fresnel, _ = emit_fresnel_dielectric(work, work.maximum(cos_oh, 0.), eta)
    denominator = work.op('add', work.op('mul', eta, cos_oh), cos_ih)
    squared = work.op('mul', denominator, denominator)
    refraction = work.op('mul', work.op('lt', cos_ih, 0.), _positive(work, squared))
    side = work.select(below, refraction, _positive(work, cos_i))
    active = work.all(lobes['usable'], lobes['rough'], _positive(work, cos_oh), side)
    cos_o = _safe(work, lobes['usable'], lobes['cos_o'])
    passed = work.op('mul', work.op('mul', _one_minus(work, fresnel), cos_oh), work.op('neg', cos_ih))
    through = work.div(passed, _safe(work, active, squared))
    scale = work.op('mul', work.select(below, through, work.op('scale', fresnel, 0.25)), work.recip(cos_o))
    distribution = work.op('mul', emit_ggx_d(work, cos_h, alpha), scale)
    masking = emit_ggx_g2(work, cos_o, _safe(work, active, work.op('abs', cos_i)), alpha)
    lobe = work.op('mul', work.op('mul', lobes['k_t'], masking), distribution)
    value = tuple(work.select(active, work.op('mul', lobe, colour), 0.) for colour in lobes['base'])
    density = work.op('mul', work.op('mul', lobes['p_glass'], emit_ggx_g1(work, cos_o, alpha)), distribution)
    return value, work.select(active, density, 0.)


def _combine(work, lobes, reflection, glass):
    """The reflection result plus the rough glass result on lanes with rough glass, the reflection result elsewhere."""
    (value, pdf), (glass_value, glass_pdf) = reflection, glass
    rough = lobes['rough']
    value = tuple(work.select(rough, work.op('add', part, extra), part)
                  for part, extra in zip(value, glass_value, strict=True))
    return value, work.select(rough, work.op('add', pdf, glass_pdf), pdf)


def _value(phases, lobes, wo, wi):
    """``(value 3-tuple, pdf)`` of every non-delta lobe for ``wi``, as the reference ``_evaluate``, in three steps."""
    reflection = phases.run(_reflection, lobes, wo, wi)
    glass = phases.run(_rough_glass, lobes, wo, wi)
    return phases.run(_combine, lobes, reflection, glass)


def _directions(work, lobes, wo, first, second):
    """The cosine-weighted diffuse direction and the GGX visible-normal reflection, from u1 and u2."""
    normal = lobes['normal']
    local, _ = emit_cosine_hemisphere(work, first, second)
    diffuse = emit_to_world(work, local, normal)
    half = emit_ggx_sample_visible(work, emit_to_local(work, wo, normal), lobes['alpha'], first, second)
    glossy = emit_reflect(work, wo, emit_to_world(work, half, normal))
    return diffuse, glossy


def _rough_direction(work, lobes, wo, choice, first, second):
    """Rough glass direction and its 0/1 refraction flag, as the reference ``_rough_direction``.

    The microfacet normal comes from the visible normals with u1 and u2; the glass draw ``(u0 - P_d - P_s) / P_t``
    reflects below ``F(wo.h)`` and refracts otherwise (never under total internal reflection).
    """
    normal, eta = lobes['normal'], lobes['eta']
    local = emit_ggx_sample_visible(work, emit_to_local(work, wo, normal), lobes['alpha_t'], first, second)
    half = emit_to_world(work, local, normal)
    cos_oh = work.maximum(emit_dot(work, wo, half), 0.)
    fresnel, cos_t = emit_fresnel_dielectric(work, cos_oh, eta)
    p_glass = lobes['p_glass']
    upper = work.op('add', lobes['p_diffuse'], lobes['p_glossy'])
    draw = work.op('mul', work.op('sub', choice, upper), work.recip(_safe(work, _positive(work, p_glass), p_glass)))
    refracts = work.op('mul', work.alu('gte', draw, fresnel), work.op('lt', fresnel, 1.))
    direction = _pick(work, refracts, emit_refract(work, wo, half, eta, cos_t), emit_reflect(work, wo, half))
    return direction, refracts


def _glass(work, lobes, wo, first):
    """Smooth glass: direction (reflection when u1 < Fresnel, else refraction), weight and the refraction flag."""
    normal, eta = lobes['normal'], lobes['eta']
    fresnel, cos_t = emit_fresnel_dielectric(work, lobes['cos_o'], eta)
    mirror = work.op('greater', fresnel, first)
    reflected = emit_reflect(work, wo, normal)
    refracted = emit_refract(work, wo, normal, eta, cos_t)
    direction = tuple(work.select(mirror, a, b) for a, b in zip(reflected, refracted, strict=True))
    p_glass = lobes['p_glass']
    scale = work.op('mul', lobes['k_t'], work.recip(_safe(work, _positive(work, p_glass), p_glass)))
    weight = tuple(work.op('mul', scale, colour) for colour in lobes['base'])
    return direction, weight, _not(work, mirror)


def _choice(work, lobes, choice):
    """0/1 masks of the diffuse lobe, the glass lobe and rough glass picked by u0 (the glossy lobe takes the rest)."""
    diffuse = work.op('greater', lobes['p_diffuse'], choice)
    upper = work.op('add', lobes['p_diffuse'], lobes['p_glossy'])
    glass = work.all(_not(work, diffuse), _positive(work, lobes['p_glass']), work.alu('gte', choice, upper))
    return diffuse, glass, work.op('mul', glass, lobes['rough'])


def _pick(work, mask, first, second):
    """Per lane ``first`` where ``mask`` holds, else ``second`` (3-tuples)."""
    return tuple(work.select(mask, a, b) for a, b in zip(first, second, strict=True))


def _result(work, lobes, picked, glass, other, value, pdf):
    """The sample outputs: the smooth glass lobe or the non-delta lobe per lane, zero on unusable lanes.

    ``picked`` is ``(is_glass, is_rough, rough_refracts)``: the glass lobe was picked, rough glass was picked and
    rough glass refracted. ``glass`` is the ``(direction, weight, refracts)`` of ``_glass``, ``other`` the
    non-delta direction and ``(value, pdf)`` its evaluation. A non-delta sample on the wrong side of the surface
    is dropped.
    """
    is_glass, is_rough, rough_refracts = picked
    glass_wi, glass_weight, refracts = glass
    usable = lobes['usable']
    is_delta = work.op('mul', is_glass, _not(work, lobes['rough']))
    through = work.op('mul', is_rough, rough_refracts)
    cos_i = emit_dot(work, lobes['normal'], other)
    side = work.select(through, work.op('lt', cos_i, 0.), _positive(work, cos_i))
    positive = work.op('mul', _positive(work, pdf), side)
    inverse = work.recip(_safe(work, positive, pdf))
    weight = tuple(work.select(positive, work.op('mul', part, inverse), 0.) for part in value)
    delta = work.op('mul', is_delta, usable)
    rest = work.all(_not(work, is_delta), usable, positive)
    return {
        'wi': tuple(work.select(usable, part, 0.) for part in _pick(work, is_delta, glass_wi, other)),
        'weight': tuple(work.select(usable, part, 0.) for part in _pick(work, is_delta, glass_weight, weight)),
        'pdf': work.select(rest, pdf, 0.),
        'delta': delta,
        'transmit': work.op('add', work.op('mul', delta, refracts), work.all(through, positive, usable)),
    }


def _store(cx, field, tiles):
    """Copy one output (a tile or a tuple of tiles) into the columns of its field."""
    tiles = tiles if isinstance(tiles, tuple) else (tiles,)
    for column, tile in enumerate(tiles):
        cx.issue('copy', field.cols(column), tile)


def emit_evaluate(cx):
    """Emit ``evaluate`` over the per-lane fields of ``cx``: reads ``material, normal, wo, wi``, writes
    ``value`` (3 columns) and ``pdf`` (1 column). Intermediates are released before returning.
    """
    fields = cx.fields
    phases = _Phases(cx)
    wo, wi = _columns(fields['wo']), _columns(fields['wi'])
    lobes = phases.run(_lobes, _columns(fields['material']), _columns(fields['normal']), wo)
    value, pdf = _value(phases, lobes, wo, wi)
    _store(cx, fields['value'], value)
    _store(cx, fields['pdf'], pdf)
    phases.release()


def emit_sample(cx):
    """Emit ``sample`` over the per-lane fields of ``cx``: reads ``material, normal, wo, u``, writes ``wi``,
    ``weight`` (3 columns each), ``pdf``, ``delta`` and ``transmit`` (1 column each; the flags as 0/1).
    Intermediates are released before returning.
    """
    fields = cx.fields
    phases = _Phases(cx)
    wo = _columns(fields['wo'])
    choice, first, second, _ = _columns(fields['u'])
    lobes = phases.run(_lobes, _columns(fields['material']), _columns(fields['normal']), wo)
    diffuse_wi, glossy_wi = phases.run(_directions, lobes, wo, first, second)
    is_diffuse, is_glass, is_rough = phases.run(_choice, lobes, choice)
    rough_wi, rough_refracts = phases.run(_rough_direction, lobes, wo, choice, first, second)
    other = phases.run(_pick, is_rough, rough_wi, glossy_wi)
    other = phases.run(_pick, is_diffuse, diffuse_wi, other)
    value, pdf = _value(phases, lobes, wo, other)
    glass = phases.run(_glass, lobes, wo, first)
    outputs = phases.run(_result, lobes, (is_glass, is_rough, rough_refracts), glass, other, value, pdf)
    for name in SAMPLE.writes:
        _store(cx, fields[name], outputs[name])
    phases.release()


def _run(shapes, dtypes, ops, outputs, inputs):
    """Kernel body shared by both builds: DMA inputs into SBUF slots, run the ops, DMA the outputs to HBM."""
    slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
    for index, field in enumerate(inputs):
        nisa.dma_copy(dst=slots[index], src=field)
    execute_ops(slots, ops)
    results = []
    for index in outputs:
        result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[index])
        results.append(result)
    return tuple(results)


def _build(kind, G):
    binding = _BINDINGS[kind]
    cx = conv.Context(G)
    for name in (*binding.reads, *binding.writes):
        cx.fields[name] = cx.temp(1, _WIDTHS[name])
    (emit_evaluate if kind == 'evaluate' else emit_sample)(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(binding.reads)
    outputs = tuple(cx.fields[name].slot for name in binding.writes)
    cx.instructions['DMA'] += inputs + len(outputs)

    if kind == 'evaluate':
        @nki.jit
        def bsdf_kernel(material, normal, wo, wi):
            return _run(shapes, dtypes, ops, outputs, (material, normal, wo, wi))
    else:
        @nki.jit
        def bsdf_kernel(material, normal, wo, u):
            return _run(shapes, dtypes, ops, outputs, (material, normal, wo, u))

    return conv.Kernel(binding.segment, binding.reads, binding.writes, G, cx.instructions, cx.slot_bytes,
                       bsdf_kernel, shapes[:inputs], (np.float32,) * inputs, output_names=binding.writes)


def build(kind, G=1):
    """Build the ``kind`` kernel (``'evaluate'`` or ``'sample'``) for ``128 * G`` rays per launch.

    Built once per ``(kind, G)`` and kept for the process. Raises ValueError for another kind or a ``G`` that
    is not a positive integer.
    """
    if kind not in _BINDINGS:
        raise ValueError(f"pathtrace_bsdf: kind must be 'evaluate' or 'sample', got {kind!r}")
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    if (kind, G) not in _BUILT:
        _BUILT[kind, G] = _build(kind, G)
    return _BUILT[kind, G]


def _group(rows):
    """The smallest power of two ``G`` with ``128 * G >= rows``, at most ``_LARGEST_G``."""
    G = 1
    while 128 * G < rows and G < _LARGEST_G:
        G *= 2
    return G


def _launch(kind, valid, arrays):
    """Launch the ``kind`` kernel over the valid lanes and return its outputs as ``(nenv, nray, width)`` arrays."""
    if any(array.dtype != np.float32 for array in arrays.values()):
        raise TypeError('pathtrace_bsdf: kernels require float32 inputs')
    binding = _BINDINGS[kind]
    nenv, nray = valid.shape
    rows = nenv * nray
    if not rows:
        return {name: np.zeros((nenv, nray, _WIDTHS[name]), np.float32) for name in binding.writes}
    kernel = build(kind, _group(rows))
    lanes = valid.reshape(rows, 1)
    data = SimpleNamespace(nenv=rows, **{name: np.where(lanes, array.reshape(rows, -1), np.float32(0))
                                         for name, array in arrays.items()})
    parts = {name: [] for name in binding.writes}
    for args in kernel.batches(data):
        outputs = kernel.simulate_batch(*args)
        outputs = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
        for name, output in zip(binding.writes, outputs, strict=True):
            parts[name].append(np.asarray(output, np.float32).reshape(-1, _WIDTHS[name]))
    return {name: np.where(lanes, np.concatenate(chunks)[:rows], np.float32(0)).reshape(nenv, nray, -1)
            for name, chunks in parts.items()}


def evaluate(material, normal, wo, wi, valid):
    """Return ``BsdfValue(value, pdf)``; same arguments, checks and result as the reference ``evaluate``.

    Runs in the kernel. Inputs must be float32 (TypeError otherwise); the result is float32.
    """
    material, normal, wo, wi, valid = _inputs(material, normal, wo, wi, valid, 'wi')
    out = _launch('evaluate', valid, {'material': material, 'normal': normal, 'wo': wo, 'wi': wi})
    return BsdfValue(out['value'], out['pdf'][..., 0])


def sample(material, normal, wo, u, valid):
    """Return ``BsdfSample(wi, weight, pdf, delta, transmit)``; same arguments, checks and result as the reference
    ``sample``.

    Runs in the kernel. Inputs must be float32 (TypeError otherwise); the result is float32 with boolean flags.
    """
    material, normal, wo, u, valid = _inputs(material, normal, wo, u, valid, 'u')
    out = _launch('sample', valid, {'material': material, 'normal': normal, 'wo': wo, 'u': u})
    delta, transmit = (out[name][..., 0] > 0.5 for name in _FLAGS)
    return BsdfSample(out['wi'], out['weight'], out['pdf'][..., 0], delta, transmit)
