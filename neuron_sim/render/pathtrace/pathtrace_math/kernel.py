# Copyright 2011-2022 Blender Foundation
# Adapted from https://projects.blender.org/blender/cycles; upstream terms apply to the original portions.
# Upstream files: intern/cycles/kernel/closure/bsdf_microfacet.h, intern/cycles/kernel/closure/bsdf_util.h,
#   intern/cycles/kernel/sample/mapping.h, intern/cycles/kernel/sample/mis.h, intern/cycles/util/math_float3.h,
#   intern/cycles/kernel/geom/geom.h (ray offset).
# Changes: NKI tile emitters batched over ray lanes, mirroring the NumPy forms of the reference role; isotropic GGX
#   only; a fixed-epsilon ray offset along the geometric normal; the basis of Duff et al. 2017; Heitz 2018 sampling.
"""Kernel emitters of the shared path-tracing formulas, for the stage kernels of the path tracer.

Each ``emit_*`` mirrors the reference function of the same name (``emit_basis`` mirrors ``orthonormal_basis``) on
float32 SBUF tiles of a ``runtime.conv.Context``. A scalar field is one tile (usually ``(1, 1)`` per lane, or
``(1, K)`` for K candidates); a vector is a 3-tuple of tiles of that shape. Parameters documented as "tile or
number" also accept a Python number, which is broadcast into a constant tile. Every emitter takes a ``PathWork``
first; every tile it returns, and every intermediate, is kept by that work until ``work.finish(*outputs)``.

Engines: element arithmetic, comparisons, selects, minimum and maximum run on the Vector engine; sine, exp and the
natural log are Scalar-engine activations; reciprocals and reciprocal square roots start from a Scalar-engine table
and refine on the Vector engine, and use the exact GpSimd forms outside the table range. A stage kernel that emits
these ops runs them with this module's ``execute_ops`` (or chains to it from its own).

Nothing here launches a kernel: these are building blocks of the stage kernels, which run in the NKI simulator for
the "simulator" device and on a NeuronCore for the "trainium" device.
"""

from math import pi

import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.primitives import prim_rsqrt
from neuron_sim.primitives import prim_trig
from neuron_sim.primitives.ray_extra import kernel as _ray_extra


class PathWork(_ray_extra._Math):
    """Tile lifetimes and the elementwise operations the path-tracing emitters need.

    Adds ``minimum``, ``maximum``, ``clip``, ``sqrt``, ``log``, ``exp``, ``sincos`` and ``div`` to the ray
    helpers. Every result is kept by the work and released by ``finish(*outputs)``, which keeps the tiles named
    as outputs alive. Never return a row or column view of a kept tile as an output: ``finish`` would release
    the whole tile under it.
    """

    def minimum(self, a, b):
        """Elementwise minimum of two tiles (or a tile and a number), Vector engine."""
        return self._pair('minimum', a, b)

    def maximum(self, a, b):
        """Elementwise maximum of two tiles (or a tile and a number), Vector engine."""
        return self._pair('maximum', a, b)

    def clip(self, a, low, high):
        """``a`` clipped to the immediates ``[low, high]``."""
        return self.maximum(self.minimum(a, float(high)), float(low))

    def sqrt(self, a):
        """Square root of ``max(a, 0)``: exactly 0 for 0 and negative input, ``inf`` for ``inf``.

        Computed as ``x * rsqrt(x)`` with the refined reciprocal square root.
        """
        value = self.maximum(a, 0.)
        positive = self.op('lt', self.op('le', value, 0.), 0.5)
        inverse = self.keep(prim_rsqrt.emit_rsqrt(self.cx, self.select(positive, value, 1.)))
        root = self.op('mul', value, inverse)
        return self.select(self.op('lt', value, float('inf')), root, float('inf'))

    def log(self, a):
        """Natural logarithm, Scalar-engine activation (op ``'log'``)."""
        out = self.keep(self.cx.temp(*a.shape))
        self.cx.ops.append(('log', out.ref(), a.ref(), None))
        self.cx.instructions['Scalar'] += 1
        return out

    def exp(self, a):
        """Exponential with the extended lower range of ``prim_trig.emit_exp``."""
        return self.keep(prim_trig.emit_exp(self.cx, a))

    def sincos(self, a):
        """``(sin, cos)`` with full range reduction (``prim_trig.emit_sincos``)."""
        return tuple(self.keep(tile) for tile in prim_trig.emit_sincos(self.cx, a))

    def div(self, a, b):
        """``a / b`` with subnormal-safe scaling (``prim_recip.emit_div``); the caller keeps ``b`` nonzero."""
        return self.keep(prim_recip.emit_div(self.cx, a, b))

    def _pair(self, name, a, b):
        b = _tile(self, b, a)
        if a.shape != b.shape:
            raise ValueError(f'{name}: tile shape mismatch {a.shape} != {b.shape}')
        return self.alu(name, a, b)


def execute_ops(slots, ops):
    """Run emitted ops: ``'minimum'``, ``'maximum'`` and ``'log'`` here, everything else as the ray kernels do."""
    for op, dst, left, right in ops:
        if op in ('minimum', 'maximum'):
            nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.minimum if op == 'minimum' else nl.maximum,
                               engine=nisa.vector_engine)
        elif op == 'log':
            nisa.activation(dst=_conv._view(slots, dst), data=_conv._view(slots, left), op=nl.log)
        else:
            _ray_extra.execute_ops(slots, ((op, dst, left, right),))


def _tile(work, value, like):
    """``value`` as a tile shaped like ``like``: tiles pass through, numbers become constant tiles."""
    if isinstance(value, _conv.Tile):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f'expected a tile or a number, got {type(value).__name__}')
    return work.const(like, float(value))


def _vector(value, name):
    if not isinstance(value, tuple) or len(value) != 3 or not all(isinstance(part, _conv.Tile) for part in value):
        raise TypeError(f'{name}: expected a 3-tuple of tiles')
    shapes = {part.shape for part in value}
    if len(shapes) != 1:
        raise ValueError(f'{name}: the three tiles must have one shape, got {sorted(shapes)}')
    return value


def _not(work, mask):
    """Logical not of a 0/1 mask."""
    return work.op('lt', mask, 0.5)


def _positive(work, value):
    """1 where ``value > 0``, else 0 (also 0 for NaN)."""
    return _not(work, work.op('le', value, 0.))


def _one_minus(work, value):
    return work.op('offset', work.op('neg', value), 1.)


def _rsqrt(work, value):
    """Reciprocal square root of a positive tile."""
    return work.keep(prim_rsqrt.emit_rsqrt(work.cx, value))


def _safe(work, mask, value):
    """``value`` where ``mask`` holds, else 1: a denominator that is never zero."""
    return work.select(mask, value, 1.)


def emit_luminance(work, rgb):
    """``0.2126 r + 0.7152 g + 0.0722 b`` of an RGB 3-tuple."""
    red, green, blue = _vector(rgb, 'luminance')
    total = work.op('scale', red, 0.2126)
    total = work.op('add', total, work.op('scale', green, 0.7152))
    return work.op('add', total, work.op('scale', blue, 0.0722))


def emit_dot(work, a, b):
    """Dot product of two 3-tuples."""
    return work.dot(_vector(a, 'dot'), _vector(b, 'dot'))


def emit_normalize(work, v):
    """Unit vector along ``v``; a zero vector stays zero."""
    v = _vector(v, 'normalize')
    length2 = work.dot(v, v)
    positive = _positive(work, length2)
    scale = work.select(positive, _rsqrt(work, _safe(work, positive, length2)), 0.)
    return tuple(work.op('mul', part, scale) for part in v)


def emit_cross(work, a, b):
    """Cross product ``a x b``."""
    (ax, ay, az), (bx, by, bz) = _vector(a, 'cross'), _vector(b, 'cross')
    return (work.op('sub', work.op('mul', ay, bz), work.op('mul', az, by)),
            work.op('sub', work.op('mul', az, bx), work.op('mul', ax, bz)),
            work.op('sub', work.op('mul', ax, by), work.op('mul', ay, bx)))


def emit_reflect(work, w, n):
    """``2 dot(w, n) n - w``."""
    w, n = _vector(w, 'reflect'), _vector(n, 'reflect')
    twice = work.op('scale', work.dot(w, n), 2.)
    return tuple(work.op('sub', work.op('mul', twice, normal), part) for part, normal in zip(w, n, strict=True))


def emit_basis(work, n):
    """Tangent and bitangent ``(t, b)`` of a unit normal (Duff et al. 2017), as ``orthonormal_basis``."""
    x, y, z = _vector(n, 'basis')
    sign = work.op('offset', work.op('scale', work.op('ge', z, 0.), 2.), -1.)
    a = work.op('neg', work.recip(work.op('add', sign, z)))
    c = work.op('mul', work.op('mul', x, y), a)
    t = (work.op('offset', work.op('mul', sign, work.op('mul', work.op('mul', x, x), a)), 1.),
         work.op('mul', sign, c),
         work.op('neg', work.op('mul', sign, x)))
    b = (c, work.op('add', sign, work.op('mul', work.op('mul', y, y), a)), work.op('neg', y))
    return t, b


def emit_to_world(work, local, n):
    """``local.x t + local.y b + local.z n`` in the frame of normal ``n``."""
    local, n = _vector(local, 'to_world'), _vector(n, 'to_world')
    t, b = emit_basis(work, n)
    return tuple(work.op('add', work.op('add', work.op('mul', local[0], t[axis]), work.op('mul', local[1], b[axis])),
                         work.op('mul', local[2], n[axis])) for axis in range(3))


def emit_to_local(work, v, n):
    """``(dot(v, t), dot(v, b), dot(v, n))`` in the frame of normal ``n``."""
    v, n = _vector(v, 'to_local'), _vector(n, 'to_local')
    t, b = emit_basis(work, n)
    return work.dot(v, t), work.dot(v, b), work.dot(v, n)


def emit_sincos_turn(work, u):
    """``(sin, cos)`` of ``2 pi u - pi``."""
    angle = work.op('offset', work.op('scale', u, 2. * pi), -pi)
    return work.sincos(angle)


def emit_cosine_hemisphere(work, u1, u2):
    """Cosine-weighted direction about +z and its pdf ``z / pi``; returns ``(direction 3-tuple, pdf)``."""
    r = work.sqrt(u1)
    sine, cosine = emit_sincos_turn(work, u2)
    z = work.sqrt(_one_minus(work, u1))
    direction = (work.op('mul', r, cosine), work.op('mul', r, sine), z)
    return direction, work.op('scale', z, 1. / pi)


def emit_uniform_cone(work, u1, u2, cos_max):
    """Uniform direction about +z inside the cone ``z >= cos_max`` (tile or number); returns a 3-tuple."""
    cos_max = _tile(work, cos_max, u1)
    z = _one_minus(work, work.op('mul', u1, _one_minus(work, cos_max)))
    r = work.sqrt(_one_minus(work, work.op('mul', z, z)))
    sine, cosine = emit_sincos_turn(work, u2)
    return work.op('mul', r, cosine), work.op('mul', r, sine), z


def emit_ggx_d(work, cos_h, alpha):
    """GGX normal distribution at ``cos_h`` for ``alpha`` (tile or number); 0 for ``cos_h <= 0``."""
    alpha = _tile(work, alpha, cos_h)
    a2 = work.op('mul', alpha, alpha)
    base = work.op('offset', work.op('mul', work.op('mul', cos_h, cos_h), work.op('offset', a2, -1.)), 1.)
    denominator = work.op('scale', work.op('mul', base, base), pi)
    valid = work.op('mul', _positive(work, cos_h), _positive(work, denominator))
    value = work.div(a2, _safe(work, valid, denominator))
    return work.select(valid, value, 0.)


def emit_ggx_lambda(work, cos, alpha):
    """Smith masking term ``lambda``; ``inf`` at ``cos = 0``; ``alpha`` is a tile or a number."""
    alpha = _tile(work, alpha, cos)
    c2 = work.op('mul', cos, cos)
    positive = _positive(work, c2)
    tan2 = work.div(_one_minus(work, c2), _safe(work, positive, c2))
    root = work.sqrt(work.op('offset', work.op('mul', work.op('mul', alpha, alpha), tan2), 1.))
    value = work.op('scale', work.op('offset', root, -1.), 0.5)
    return work.select(positive, value, float('inf'))


def emit_ggx_g1(work, cos, alpha):
    """Smith masking ``1 / (1 + lambda(cos))``."""
    return work.recip(work.op('offset', emit_ggx_lambda(work, cos, alpha), 1.))


def emit_ggx_g2(work, cos_o, cos_i, alpha):
    """Height-correlated masking-shadowing ``1 / (1 + lambda(cos_o) + lambda(cos_i))``."""
    total = work.op('add', emit_ggx_lambda(work, cos_o, alpha), emit_ggx_lambda(work, cos_i, alpha))
    return work.recip(work.op('offset', total, 1.))


def emit_ggx_sample_visible(work, wo_local, alpha, u1, u2):
    """Visible-normal GGX half vector (Heitz 2018) in the local frame, as a 3-tuple."""
    wx, wy, wz = _vector(wo_local, 'ggx_sample_visible')
    alpha = _tile(work, alpha, wx)
    v = emit_normalize(work, (work.op('mul', alpha, wx), work.op('mul', alpha, wy), wz))
    l2 = work.op('add', work.op('mul', v[0], v[0]), work.op('mul', v[1], v[1]))
    positive = _positive(work, l2)
    inverse = _rsqrt(work, _safe(work, positive, l2))
    t1 = (work.select(positive, work.op('mul', work.op('neg', v[1]), inverse), 1.),
          work.select(positive, work.op('mul', v[0], inverse), 0.),
          work.const(l2, 0.))
    t2 = emit_cross(work, v, t1)
    r = work.sqrt(u1)
    sine, cosine = emit_sincos_turn(work, u2)
    p1 = work.op('mul', r, cosine)
    p2 = work.op('mul', r, sine)
    w = work.op('scale', work.op('offset', v[2], 1.), 0.5)
    lift = work.sqrt(_one_minus(work, work.op('mul', p1, p1)))
    p2 = work.op('add', work.op('mul', _one_minus(work, w), lift), work.op('mul', w, p2))
    pz = work.sqrt(work.op('sub', _one_minus(work, work.op('mul', p1, p1)), work.op('mul', p2, p2)))
    normal = tuple(work.op('add', work.op('add', work.op('mul', p1, t1[axis]), work.op('mul', p2, t2[axis])),
                           work.op('mul', pz, v[axis])) for axis in range(3))
    return emit_normalize(work, (work.op('mul', alpha, normal[0]), work.op('mul', alpha, normal[1]),
                                 work.maximum(normal[2], 0.)))


def emit_schlick(work, f0, c):
    """``f0 + (1 - f0) (1 - c)^5``; ``f0`` is a tile, a number or an RGB 3-tuple (then a 3-tuple is returned)."""
    m = _one_minus(work, c)
    m2 = work.op('mul', m, m)
    m5 = work.op('mul', work.op('mul', m2, m2), m)

    def one(f):
        f = _tile(work, f, c)
        return work.op('add', f, work.op('mul', _one_minus(work, f), m5))

    if isinstance(f0, tuple):
        return tuple(one(part) for part in _vector(f0, 'schlick'))
    return one(f0)


def emit_fresnel_dielectric(work, cos_i, eta):
    """Dielectric Fresnel ``(F, cos_t)``; total internal reflection gives ``(1, 0)``; ``eta`` tile or number."""
    eta = _tile(work, eta, cos_i)
    s2 = work.op('mul', work.op('mul', eta, eta), _one_minus(work, work.op('mul', cos_i, cos_i)))
    passing = _not(work, work.op('ge', s2, 1.))
    cos_t = work.sqrt(_one_minus(work, s2))
    ec = work.op('mul', eta, cos_i)
    et = work.op('mul', eta, cos_t)
    terms = []
    for numerator, denominator in ((work.op('sub', ec, cos_t), work.op('add', ec, cos_t)),
                                   (work.op('sub', cos_i, et), work.op('add', cos_i, et))):
        nonzero = _not(work, work.op('le', work.op('abs', denominator), 0.))
        ratio = work.div(numerator, _safe(work, nonzero, denominator))
        terms.append(work.op('mul', ratio, ratio))
    reflectance = work.op('scale', work.op('add', *terms), 0.5)
    return work.select(passing, reflectance, 1.), work.select(passing, cos_t, 0.)


def emit_refract(work, w, n, eta, cos_t):
    """``-eta w + (eta dot(w, n) - cos_t) n``; ``eta`` is a tile or a number."""
    w, n = _vector(w, 'refract'), _vector(n, 'refract')
    eta = _tile(work, eta, cos_t)
    k = work.op('sub', work.op('mul', eta, work.dot(w, n)), cos_t)
    return tuple(work.op('sub', work.op('mul', k, normal), work.op('mul', eta, part))
                 for part, normal in zip(w, n, strict=True))


def emit_power_heuristic(work, a, b):
    """``a^2 / (a^2 + b^2)``, 0 when both are 0."""
    a2 = work.op('mul', a, a)
    total = work.op('add', a2, work.op('mul', b, b))
    positive = _positive(work, total)
    return work.select(positive, work.div(a2, _safe(work, positive, total)), 0.)


def emit_offset_origin(work, p, n, w, eps):
    """``p + n eps sign(dot(n, w))`` with sign(0) = +1; ``eps`` is a tile or a number."""
    p, n, w = _vector(p, 'offset_origin'), _vector(n, 'offset_origin'), _vector(w, 'offset_origin')
    sign = work.op('offset', work.op('scale', work.op('ge', work.dot(n, w), 0.), 2.), -1.)
    step = work.op('scale', sign, float(eps)) if not isinstance(eps, _conv.Tile) else work.op('mul', sign, eps)
    return tuple(work.op('add', point, work.op('mul', normal, step)) for point, normal in zip(p, n, strict=True))


# As the reference: a perpendicular tangent part of squared length at most this counts as zero.
_TANGENT_TINY = 1e-12


def emit_tangent_frame(work, n, t):
    """Tangent frame ``(t', b)`` of a unit normal ``n`` and a tangent ``t``, as ``tangent_frame``.

    ``t' = normalize(t - dot(t, n) n)``, ``b = cross(n, t')``; both are zero where the perpendicular part of ``t``
    has a squared length of at most 1e-12. Returns two 3-tuples.
    """
    n, t = _vector(n, 'tangent_frame'), _vector(t, 'tangent_frame')
    along = work.dot(t, n)
    perpendicular = tuple(work.op('sub', part, work.op('mul', along, normal))
                          for part, normal in zip(t, n, strict=True))
    length2 = work.dot(perpendicular, perpendicular)
    usable = _not(work, work.op('le', length2, _TANGENT_TINY))
    scale = work.select(usable, _rsqrt(work, _safe(work, usable, length2)), 0.)
    tangent = tuple(work.op('mul', part, scale) for part in perpendicular)
    return tangent, emit_cross(work, n, tangent)


def emit_perturb_normal(work, n, t, local):
    """``normalize(local.x t' + local.y b + local.z n)`` with ``(t', b) = tangent_frame(n, t)``, as
    ``perturb_normal``: ``n`` unchanged where the frame or the combined vector is zero. Returns a 3-tuple.
    """
    n, t, local = _vector(n, 'perturb_normal'), _vector(t, 'perturb_normal'), _vector(local, 'perturb_normal')
    tangent, bitangent = emit_tangent_frame(work, n, t)
    combined = tuple(work.op('add', work.op('add', work.op('mul', local[0], tangent[axis]),
                                            work.op('mul', local[1], bitangent[axis])),
                             work.op('mul', local[2], n[axis])) for axis in range(3))
    mapped = emit_normalize(work, combined)
    usable = work.op('mul', _positive(work, work.dot(tangent, tangent)), _positive(work, work.dot(mapped, mapped)))
    return tuple(work.select(usable, part, normal) for part, normal in zip(mapped, n, strict=True))
