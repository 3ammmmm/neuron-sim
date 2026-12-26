# Copyright 2011-2022 Blender Foundation
# Adapted from https://projects.blender.org/blender/cycles; upstream terms apply to the original portions.
# Upstream files: intern/cycles/kernel/light/sample.h, intern/cycles/kernel/light/point.h,
#   intern/cycles/kernel/light/spot.h, intern/cycles/kernel/light/area.h, intern/cycles/kernel/light/distant.h.
# Changes: NKI tile emission batched over ray lanes, one environment per 128-lane group; uniform light choice by a
#   one-hot over the light list; light constants baked into the kernel; spheres sampled by their subtended cone;
#   rectangles and boxes sampled uniformly by area; MuJoCo spot attenuation; a fixed-epsilon shadow-ray offset;
#   suns (distant.h) sampled uniformly over their cone with 1 - cos as a compile-time constant; the environment
#   sampled and evaluated through its SBUF-resident importance table in the frame of the per-lane light axes;
#   light of escaping rays (suns, environment) with the power heuristic.
"""Next-event light samples, the light pdf of a hit and the light of escaping rays as NKI kernels (devices
"simulator" and "trainium").

The kernels compute exactly the formulas of the reference role (see ``reference.py``). Layout: every lane holds one
ray; a group of 128 lanes holds rays of one environment, and the environment's light frames (``light_pos`` as a
``(3, N)`` table, ``light_axes`` as ``(9, N)``) are copied into every lane of its group. ``G`` groups go into one
launch. A lane picks its light with a one-hot row over the N lights (from ``u0`` for ``light_sample``, from the
light index for ``light_pdf``) and gathers the light's frame and constants with one multiply and one row sum per
table, so the cost is dense in N but every formula is emitted once per light kind present in the scene. The light
constants (kind, colour, size, area, spot cutoff and exponent, shadow flag, box face probabilities) are compile-time
constants of the build, which is cached on the model per scene settings and ``G``.

Suns are sampled over their cone like the reference (``1 - cos`` of the half angle is a constant computed on the
host without cancellation). The environment's importance table (``pathtrace_environment.kernel.constants``) is
copied into every partition once per launch with ``'table'`` ops; ``pathtrace_environment.kernel.emit_sample`` and
``emit_evaluate`` work in the environment's own frame, and the kernels turn directions with the environment's axes
from ``light_axes``, so a rotated environment needs no new build. Every kernel runs its ops with
``pathtrace_environment.kernel.execute_ops`` (which hands every op it does not know to ``pathtrace_math``).

``light_miss`` (``build_miss``, ``emit_miss``) gives the light of rays that left the scene: the background, or the
environment, plus the suns whose cone holds the ray, weighted by the power heuristic. The light count, the sun
constants, ``mis``, ``camera`` and the background are build constants; a scene without lights is allowed (the
light tables then hold one zero column). A lane whose inputs are all zero gives finite values (a zero direction is
read as +z).

What runs where: the formulas run in the kernel, in the NKI simulator for "simulator" or on a NeuronCore for
"trainium" (every launch goes through ``Kernel.simulate_batch``, a standalone launch that uploads its inputs and
downloads its outputs). The host checks the arguments, packs the lanes, unpacks the results and applies the
invalid-lane rule (zeros, ``MISS`` distances, False flags). Inputs must be float32.
"""

from itertools import batched
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives import prim_rsqrt
from neuron_sim.render.pathtrace.pathtrace_environment import kernel as _environment
from neuron_sim.render.pathtrace.pathtrace_light_sample import reference as _reference
from neuron_sim.render.pathtrace.pathtrace_light_sample.static import BINDING, MISS_LIGHT, PDF
from neuron_sim.render.pathtrace.pathtrace_math import kernel as _math
from neuron_sim.render.pathtrace.pathtrace_scene.static import (
    BOX, DIRECTIONAL, ENVIRONMENT, MISS, POINT, RECT, SPHERE, SPOT, SUN,
)
from neuron_sim.runtime import conv

_LANES = 128
_LARGEST_G = 8
_TABLES = 2  # the first two inputs (light_pos, light_axes) are per-environment tables of N columns
_ROWS_OF = {'light_pos': 3, 'light_axes': 9, 'position': 3, 'normal': 3, 'u': 4, 'origin': 3, 'light': 1,
            'direction': 3, 'distance': 1, 'radiance': 3, 'pdf': 1, 'delta': 1, 'castshadow': 1, 'bsdf_pdf': 1}


def build(scene, G=1):
    """The ``light_sample`` kernel of ``scene`` for ``G`` groups of 128 rays per launch, cached on the model."""
    _check_group(G)
    _reference._count(scene)
    return scene.model.cache((__name__, 'light_sample', scene.key, G),
                             lambda: _build(scene, G, BINDING, emit, _sample_function))


def build_pdf(scene, G=1):
    """The ``light_pdf`` kernel of ``scene`` for ``G`` groups of 128 rays per launch, cached on the model."""
    _check_group(G)
    _reference._count(scene)
    return scene.model.cache((__name__, 'light_pdf', scene.key, G),
                             lambda: _build(scene, G, PDF, emit_pdf, _pdf_function))


def build_miss(scene, G=1, mis=True, camera=False, background=(0., 0., 0.)):
    """The ``light_miss`` kernel of ``scene`` for ``G`` groups of 128 rays per launch, cached on the model.

    ``mis``, ``camera`` and ``background`` (three finite floats) are build constants, as in
    ``reference.light_miss``. The scene may have no light.
    """
    _check_group(G)
    mis, camera, background = bool(mis), bool(camera), _reference._background(background)

    def emitter(cx, scene):
        emit_miss(cx, scene, mis=mis, camera=camera, background=background)

    return scene.model.cache((__name__, 'light_miss', scene.key, G, mis, camera, background),
                             lambda: _build(scene, G, MISS_LIGHT, emitter, _miss_function))


# Emission


def _rows(tile, count):
    """The first ``count`` rows of a tile as ``(1, width)`` views."""
    return tuple(tile.rows(index, 1) for index in range(count))


def _not(work, mask):
    return work.op('lt', mask, 0.5)


def _positive(work, value):
    """1 where ``value > 0``, else 0."""
    return _not(work, work.op('le', value, 0.))


def _mask(work, value):
    """A clean 0/1 mask from a gathered 0/1 value."""
    return work.op('ge', value, 0.5)


def _one_minus(work, value):
    return work.op('offset', work.op('neg', value), 1.)


def _select3(work, mask, yes, no):
    return tuple(work.select(mask, a, b) for a, b in zip(yes, no, strict=True))


def _any(work, masks):
    """Sum of disjoint 0/1 masks (a mask again)."""
    total = masks[0]
    for mask in masks[1:]:
        total = work.op('add', total, mask)
    return total


def _inverse_length(work, r2):
    """``(1 / sqrt(r2) where r2 > 0 else 0, mask r2 > 0)``."""
    positive = _positive(work, r2)
    root = work.keep(prim_rsqrt.emit_rsqrt(work.cx, work.select(positive, r2, 1.)))
    return work.select(positive, root, 0.), positive


def _onehot(work, value, count, shift, first_always):
    """``(1, N)`` one-hot row of the light index held in ``value``.

    Column j is ``[value >= j - shift] - [value >= j + 1 - shift]`` (the last column keeps its first term), so for
    ``value = u0 N`` and ``shift = 0`` it marks ``min(floor(u0 N), N - 1)``; ``first_always`` makes column 0's first
    term 1 (the clip at 0). With ``shift = 0.5`` an integer index is marked and -1 marks nothing.
    """
    cx = work.cx
    at_least = work.keep(cx.temp(1, count))
    for column in range(count):
        part = at_least.cols(column)
        if column == 0 and first_always:
            cx.issue('fill', part, part, 1.)
        else:
            cx.issue('ge', part, value, float(column) - shift)
    onehot = work.keep(cx.temp(1, count))
    if count > 1:
        cx.issue('sub', onehot.cols(0, count - 1), at_least.cols(0, count - 1), at_least.cols(1, count - 1))
    cx.issue('copy', onehot.cols(count - 1), at_least.cols(count - 1))
    return onehot


def _gather(work, table, onehot):
    """Per-lane column of ``table`` (rows, N) picked by the one-hot row: ``(rows, 1)``, kept by ``work``."""
    cx = work.cx
    scratch = _math.PathWork(cx)
    product = scratch.op('mul_rows', table, onehot)
    result = work.keep(cx.temp(table.shape[0], 1))
    cx.issue('sum_cols', result, product)
    scratch.finish()
    return result


def _gather_constants(work, table, onehot):
    """Fill the constant light table ``(rows, N)`` (runs of equal values per fill) and gather it per lane."""
    cx = work.cx
    rows, count = table.shape
    scratch = _math.PathWork(cx)
    tile = scratch.keep(cx.temp(rows, count))
    cx.issue('fill', tile, tile, 0.)
    values = table.astype(np.float32)
    for row in range(rows):
        start = 0
        for end in range(1, count + 1):
            if end == count or values[row, end] != values[row, start]:
                if values[row, start] != 0:
                    part = tile.rows(row, 1).cols(start, end - start)
                    cx.issue('fill', part, part, float(values[row, start]))
                start = end
    result = _gather(work, tile, onehot)
    scratch.finish()
    return result


def _environment_tiles(work, table):
    """Tiles of ``pathtrace_environment.kernel.constants(table)``, filled in every partition by ``'table'`` ops."""
    cx = work.cx
    tiles = {}
    for name, values in _environment.constants(table).items():
        tile = work.keep(cx.temp(1, values.shape[1]))
        cx.ops.append(('table', tile.slot, _LANES, np.repeat(values, _LANES, axis=0)))
        cx.instructions['DMA'] += 1
        tiles[name] = tile
    return tiles


def _local_table(scene):
    """The scene's environment table in its own frame (identity axes).

    The kernels turn directions with the per-lane axes of ``light_axes`` instead of a compile-time rotation.
    """
    _reference._environment_light(scene)
    return scene.environment._replace(axes=np.eye(3))


def _turn(work, axes, v, transpose=False):
    """``axes @ v`` (``axes.T @ v`` when ``transpose``) with a per-lane 3 x 3 frame of tiles ``axes[row][col]``."""
    out = []
    for i in range(3):
        total = None
        for j in range(3):
            term = work.op('mul', axes[j][i] if transpose else axes[i][j], v[j])
            total = term if total is None else work.op('add', total, term)
        out.append(total)
    return tuple(out)


def _unit_or_up(work, v):
    """``v`` where it is non-zero (and not NaN), else +z: a direction every table lookup can take.

    ``v . v > 0`` is ``ge(0) and not le(0)``: every comparison with NaN is false, so ``not le(0)`` alone (as in
    ``_positive``) would keep a NaN direction.
    """
    square = _math.emit_dot(work, v, v)
    usable = work.op('mul', work.op('ge', square, 0.), _positive(work, square))
    return (work.select(usable, v[0], 0.), work.select(usable, v[1], 0.), work.select(usable, v[2], 1.))


def _cone(work, r2, radius2):
    """``(outside, cos_max, one_minus)`` of a sphere seen at squared distance ``r2``, as ``reference._cone``."""
    outside = _not(work, work.alu('gte', radius2, r2))
    s = work.select(outside, work.div(radius2, work.select(outside, r2, 1.)), 1.)
    cos_max = work.sqrt(_one_minus(work, s))
    return outside, cos_max, work.div(s, work.op('offset', cos_max, 1.))


def _sphere_pdf(work, pmf, outside, one_minus):
    """``(pmf / (2 pi one_minus) where usable else 0, usable)``."""
    usable = work.op('mul', outside, _positive(work, one_minus))
    pdf = work.div(work.const(one_minus, pmf / (2. * pi)), work.select(usable, one_minus, 1.))
    return work.select(usable, pdf, 0.), usable


def _surface_pdf(work, pmf, inv_area, e2, cos_l):
    """``(pmf inv_area e2 / cos_l where cos_l > 0 else 0, mask cos_l > 0)``."""
    usable = _positive(work, cos_l)
    numerator = work.op('scale', work.op('mul', inv_area, e2), pmf)
    pdf = work.div(numerator, work.select(usable, cos_l, 1.))
    return work.select(usable, pdf, 0.), usable


def _surface_point(work, k, c, axes, u, kinds):
    """Uniform point on a rectangle or a chosen box face and its outward normal, as ``reference._surface_point``."""
    a = work.op('offset', work.op('scale', u[1], 2.), -1.)
    b = work.op('offset', work.op('scale', u[2], 2.), -1.)
    sx, sy, sz = (k.rows(_reference._SIZE + axis, 1) for axis in range(3))
    if BOX not in kinds:
        # Rectangles only: always the +z face of zero thickness.
        q = (work.op('mul', a, sx), work.op('mul', b, sy), work.const(a, 0.))
        normal = tuple(axes[row][2] for row in range(3))
    else:
        face = work.alu('gte', u[3], k.rows(_reference._FACES, 1))
        for index in range(1, 5):
            face = work.op('add', face, work.alu('gte', u[3], k.rows(_reference._FACES + index, 1)))
        axis0 = work.op('lt', face, 1.5)
        axis2 = work.op('ge', face, 3.5)
        axis1 = work.op('mul', _not(work, axis0), _not(work, axis2))
        even = work.op('lt', face, 0.5)
        for low in (1.5, 3.5):
            even = work.op('add', even, work.op('mul', work.op('ge', face, low), work.op('lt', face, low + 1.)))
        sign = work.op('offset', work.op('scale', even, 2.), -1.)
        q = (work.select(axis0, work.op('mul', sign, sx), work.op('mul', a, sx)),
             work.select(axis1, work.op('mul', sign, sy),
                         work.select(axis0, work.op('mul', a, sy), work.op('mul', b, sy))),
             work.select(axis2, work.op('mul', sign, sz), work.op('mul', b, sz)))
        normal = tuple(work.op('mul', sign, work.select(axis0, axes[row][0], work.select(axis1, axes[row][1],
                                                                                          axes[row][2])))
                       for row in range(3))
    point = []
    for row in range(3):
        value = c[row]
        for column in range(3):
            value = work.op('add', value, work.op('mul', axes[row][column], q[column]))
        point.append(value)
    return tuple(point), normal


def emit(cx, scene):
    """Emit ``light_sample`` over the fields of ``cx`` (see ``BINDING``), one ray per lane.

    Inputs: ``light_pos (3, N)``, ``light_axes (9, N)`` (row ``3 i + j`` is ``R[i, j]``), ``position (3, 1)``,
    ``normal (3, 1)``, ``u (4, 1)``. Outputs: ``origin (3, 1)``, ``direction (3, 1)``, ``distance (1, 1)``,
    ``radiance (3, 1)``, ``pdf (1, 1)``, ``delta (1, 1)`` and ``castshadow (1, 1)`` as 0/1. With an environment
    light the importance table is filled into SBUF here and the ops need ``pathtrace_environment.kernel.execute_ops``.
    """
    count = _reference._count(scene)
    kinds = {int(kind) for kind in scene.lights.kind}
    fields = cx.fields
    work = _math.PathWork(cx)
    x = _rows(fields['position'], 3)
    normal = _rows(fields['normal'], 3)
    u = _rows(fields['u'], 4)
    pmf = 1. / count
    onehot = _onehot(work, work.op('scale', u[0], float(count)), count, 0., True)
    k = _gather_constants(work, _reference._constants(scene), onehot)
    c = _rows(_gather(work, fields['light_pos'], onehot), 3)
    frame = _gather(work, fields['light_axes'], onehot)
    axes = tuple(tuple(frame.rows(3 * row + column, 1) for column in range(3)) for row in range(3))
    z = tuple(axes[row][2] for row in range(3))
    is_kind = {kind: _mask(work, k.rows(kind, 1)) for kind in kinds}
    color = _rows(k.rows(_reference._COLOR, 3), 3)
    zero = work.const(x[0], 0.)
    probability = work.const(x[0], pmf)
    direction, distance, radiance, pdf, ok = (zero,) * 3, zero, (zero,) * 3, zero, zero

    if kinds & {POINT, SPOT, SPHERE}:
        d = tuple(work.op('sub', c[axis], x[axis]) for axis in range(3))
        r2 = _math.emit_dot(work, d, d)
        inverse, near = _inverse_length(work, r2)
        toward = tuple(work.op('mul', part, inverse) for part in d)

    if kinds & {POINT, SPOT}:
        scale = work.op('mul', inverse, inverse)
        point_ok = near
        if SPOT in kinds:
            cos_a = work.op('neg', _math.emit_dot(work, toward, z))
            exponent = k.rows(_reference._EXPONENT, 1)
            power = work.exp(work.op('mul', exponent, work.log(work.maximum(cos_a, _reference._TINY))))
            flat = _not(work, _positive(work, exponent))
            factor = work.select(_positive(work, cos_a), power, flat)
            factor = work.op('mul', factor, work.alu('gte', cos_a, k.rows(_reference._COS_CUTOFF, 1)))
            factor = work.select(is_kind[SPOT], factor, 1.)
            point_ok = work.op('mul', near, _positive(work, factor))
            scale = work.op('mul', scale, factor)
        toward_light = _any(work, [is_kind[kind] for kind in (POINT, SPOT) if kind in kinds])
        direction = _select3(work, toward_light, toward, direction)
        distance = work.select(toward_light, work.op('mul', r2, inverse), distance)
        radiance = _select3(work, toward_light, tuple(work.op('mul', part, scale) for part in color), radiance)
        pdf = work.select(toward_light, probability, pdf)
        ok = work.select(toward_light, point_ok, ok)

    if DIRECTIONAL in kinds:
        mask = is_kind[DIRECTIONAL]
        direction = _select3(work, mask, tuple(work.op('neg', part) for part in z), direction)
        radiance = _select3(work, mask, color, radiance)
        pdf = work.select(mask, probability, pdf)
        ok = work.select(mask, mask, ok)

    if SPHERE in kinds:
        mask = is_kind[SPHERE]
        size = k.rows(_reference._SIZE, 1)
        radius2 = work.op('mul', size, size)
        outside, cos_max, one_minus = _cone(work, r2, radius2)
        local = _math.emit_uniform_cone(work, u[1], u[2], cos_max)
        sphere_dir = _math.emit_to_world(work, local, toward)
        sphere_pdf, sphere_ok = _sphere_pdf(work, pmf, outside, one_minus)
        direction = _select3(work, mask, sphere_dir, direction)
        radiance = _select3(work, mask, color, radiance)
        pdf = work.select(mask, sphere_pdf, pdf)
        ok = work.select(mask, sphere_ok, ok)

    if kinds & {RECT, BOX}:
        mask = mask_surface = _any(work, [is_kind[kind] for kind in (RECT, BOX) if kind in kinds])
        point, surface_normal = _surface_point(work, k, c, axes, u, kinds)
        e = tuple(work.op('sub', point[axis], x[axis]) for axis in range(3))
        e2 = _math.emit_dot(work, e, e)
        surface_inverse, surface_near = _inverse_length(work, e2)
        surface_dir = tuple(work.op('mul', part, surface_inverse) for part in e)
        cos_l = work.op('neg', _math.emit_dot(work, surface_dir, surface_normal))
        surface_pdf, facing = _surface_pdf(work, pmf, k.rows(_reference._INV_AREA, 1), e2, cos_l)
        direction = _select3(work, mask, surface_dir, direction)
        distance = work.select(mask, work.op('mul', e2, surface_inverse), distance)
        radiance = _select3(work, mask, color, radiance)
        pdf = work.select(mask, work.op('mul', surface_pdf, surface_near), pdf)
        ok = work.select(mask, work.op('mul', facing, surface_near), ok)

    if SUN in kinds:
        mask = is_kind[SUN]
        one_minus = k.rows(_reference._ONE_MINUS, 1)
        t = work.op('mul', u[1], one_minus)
        r = work.sqrt(work.op('mul', t, work.op('offset', work.op('neg', t), 2.)))
        sine, cosine = _math.emit_sincos_turn(work, u[2])
        local = (work.op('mul', r, cosine), work.op('mul', r, sine), _one_minus(work, t))
        sun_dir = _math.emit_to_world(work, local, tuple(work.op('neg', part) for part in z))
        usable = _positive(work, one_minus)
        unit = work.div(work.const(one_minus, 1. / (2. * pi)), work.select(usable, one_minus, 1.))
        unit = work.select(usable, unit, 0.)
        direction = _select3(work, mask, sun_dir, direction)
        radiance = _select3(work, mask, tuple(work.op('mul', part, unit) for part in color), radiance)
        pdf = work.select(mask, work.op('scale', unit, pmf), pdf)
        ok = work.select(mask, usable, ok)

    if ENVIRONMENT in kinds:
        mask = is_kind[ENVIRONMENT]
        table = _local_table(scene)
        tiles = _environment_tiles(work, table)
        local, seen, env_pdf = _environment.emit_sample(work, tiles, table, u[1], u[2])
        direction = _select3(work, mask, _turn(work, axes, local), direction)
        radiance = _select3(work, mask, tuple(work.op('mul', a, b) for a, b in zip(color, seen, strict=True)),
                            radiance)
        pdf = work.select(mask, work.op('scale', env_pdf, pmf), pdf)
        ok = work.select(mask, _positive(work, env_pdf), ok)

    epsilon = float(scene.epsilon)
    origin = _math.emit_offset_origin(work, x, normal, direction, epsilon)
    # Area lights: the length to the light surface along the shadow ray from its own origin, as the reference.
    if SPHERE in kinds:
        d_o = tuple(work.op('sub', c[axis], origin[axis]) for axis in range(3))
        b_o = _math.emit_dot(work, sphere_dir, d_o)
        reach = work.op('sub', radius2, work.op('sub', _math.emit_dot(work, d_o, d_o), work.op('mul', b_o, b_o)))
        distance = work.select(is_kind[SPHERE], work.op('sub', b_o, work.sqrt(reach)), distance)
    if kinds & {RECT, BOX}:
        across = tuple(work.op('sub', origin[axis], point[axis]) for axis in range(3))
        plane = work.div(_math.emit_dot(work, across, surface_normal), work.select(facing, cos_l, 1.))
        distance = work.select(work.op('mul', mask_surface, facing), plane, distance)
    distance = work.maximum(work.op('offset', distance, -2. * epsilon), 0.)
    for kind in (DIRECTIONAL, SUN, ENVIRONMENT):
        if kind in kinds:
            distance = work.select(is_kind[kind], work.const(zero, MISS), distance)
    radiance = tuple(work.select(ok, part, 0.) for part in radiance)
    pdf = work.select(ok, pdf, 0.)
    delta_kinds = [is_kind[kind] for kind in (SPOT, DIRECTIONAL, POINT) if kind in kinds]
    delta = _any(work, delta_kinds) if delta_kinds else zero
    results = {'origin': origin, 'direction': direction, 'distance': (distance,), 'radiance': radiance,
               'pdf': (pdf,), 'delta': (delta,), 'castshadow': (k.rows(_reference._CASTSHADOW, 1),)}
    for name, parts in results.items():
        for row, part in enumerate(parts):
            cx.issue('copy', fields[name].rows(row, 1), part)
    work.finish()


def emit_pdf(cx, scene):
    """Emit ``light_pdf`` over the fields of ``cx`` (see ``PDF``), one ray per lane.

    Inputs: ``light_pos (3, N)``, ``light_axes (9, N)`` (not read: the hit normal is an input), ``origin (3, 1)``,
    ``position (3, 1)``, ``normal (3, 1)`` and ``light (1, 1)`` the light index as a float (-1: none). Output:
    ``pdf (1, 1)``.
    """
    count = _reference._count(scene)
    kinds = {int(kind) for kind in scene.lights.kind}
    fields = cx.fields
    work = _math.PathWork(cx)
    origin = _rows(fields['origin'], 3)
    position = _rows(fields['position'], 3)
    normal = _rows(fields['normal'], 3)
    pmf = 1. / count
    onehot = _onehot(work, fields['light'], count, 0.5, False)
    k = _gather_constants(work, _reference._constants(scene), onehot)
    pdf = work.const(origin[0], 0.)

    if SPHERE in kinds:
        c = _rows(_gather(work, fields['light_pos'], onehot), 3)
        d = tuple(work.op('sub', c[axis], origin[axis]) for axis in range(3))
        size = k.rows(_reference._SIZE, 1)
        outside, _, one_minus = _cone(work, _math.emit_dot(work, d, d), work.op('mul', size, size))
        sphere_pdf, _ = _sphere_pdf(work, pmf, outside, one_minus)
        pdf = work.select(_mask(work, k.rows(SPHERE, 1)), sphere_pdf, pdf)

    if kinds & {RECT, BOX}:
        e = tuple(work.op('sub', position[axis], origin[axis]) for axis in range(3))
        e2 = _math.emit_dot(work, e, e)
        inverse, near = _inverse_length(work, e2)
        cos_l = work.op('neg', work.op('mul', _math.emit_dot(work, normal, e), inverse))
        if BOX in kinds:
            cos_l = work.select(_mask(work, k.rows(_reference._TWO_SIDED, 1)), work.op('abs', cos_l), cos_l)
        surface_pdf, _ = _surface_pdf(work, pmf, k.rows(_reference._INV_AREA, 1), e2, cos_l)
        mask = _any(work, [_mask(work, k.rows(kind, 1)) for kind in (RECT, BOX) if kind in kinds])
        pdf = work.select(mask, work.op('mul', surface_pdf, near), pdf)

    cx.issue('copy', fields['pdf'], pdf)
    work.finish()


def emit_miss(cx, scene, mis=True, camera=False, background=(0., 0., 0.)):
    """Emit ``light_miss`` over the fields of ``cx`` (see ``MISS_LIGHT``), one ray per lane.

    Inputs: ``light_pos (3, C)`` (not read), ``light_axes (9, C)`` with ``C = max(N, 1)``, ``direction (3, 1)``,
    ``bsdf_pdf (1, 1)``, ``delta (1, 1)`` as 0/1. Output: ``radiance (3, 1)``. ``mis``, ``camera`` and
    ``background`` as in ``reference.light_miss``. A zero (or NaN) direction is read as +z, so a lane whose inputs
    are all zero gives finite values. With an environment the ops need ``pathtrace_environment.kernel.execute_ops``.
    """
    lights = scene.lights
    count = len(lights.kind)
    background = _reference._background(background)
    fields = cx.fields
    work = _math.PathWork(cx)
    d = _unit_or_up(work, _rows(fields['direction'], 3))
    frame = fields['light_axes']
    pmf = 1. / count if count else 0.
    weighted = _not(work, _mask(work, fields['delta'])) if mis else None

    def weight(light_pdf):
        """The MIS weight tile of a light found with pdf ``light_pdf``, or None for weight 1."""
        if weighted is None:
            return None
        return work.select(weighted, _math.emit_power_heuristic(work, fields['bsdf_pdf'], light_pdf), 1.)

    radiance = [work.const(d[0], value) for value in background]
    light = _reference._environment_light(scene)
    if light is not None and not (camera and not scene.settings.environment.visible):
        table = _local_table(scene)
        tiles = _environment_tiles(work, table)
        axes = tuple(tuple(frame.rows(3 * row + column, 1).cols(light) for column in range(3)) for row in range(3))
        local = _unit_or_up(work, _turn(work, axes, d, transpose=True))
        seen, env_pdf = _environment.emit_evaluate(work, tiles, table, local)
        w = weight(work.op('scale', env_pdf, pmf))
        for channel in range(3):
            value = work.op('scale', seen[channel], float(lights.color[light][channel]))
            radiance[channel] = value if w is None else work.op('mul', value, w)

    constants = _reference._table(lights, count)
    for sun in np.flatnonzero(np.asarray(lights.kind) == SUN):
        one_minus = float(constants[_reference._ONE_MINUS, sun])
        if not one_minus > 0:
            continue
        unit = 1. / (2. * pi * one_minus)
        axis = tuple(frame.rows(3 * row + 2, 1).cols(int(sun)) for row in range(3))
        inside = work.op('ge', work.op('neg', _math.emit_dot(work, d, axis)),
                         float(np.float32(constants[_reference._COS_ANGLE, sun])))
        w = weight(work.const(d[0], pmf * unit))
        for channel in range(3):
            value = float(lights.color[sun][channel]) * unit
            contribution = work.const(d[0], value) if w is None else work.op('scale', w, value)
            radiance[channel] = work.op('add', radiance[channel], work.select(inside, contribution, 0.))

    for row, part in enumerate(radiance):
        cx.issue('copy', fields['radiance'].rows(row, 1), part)
    work.finish()


# Kernel construction and launches


def _check_group(G):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')


def _slots(shapes, dtypes):
    """SBUF tiles of every slot of a build, in the dtype it was allocated with (index tiles are integers)."""
    return [nl.ndarray(shape, dtype, buffer=nl.sbuf) for shape, dtype in zip(shapes, dtypes, strict=True)]


def _sample_function(shapes, dtypes, ops, outputs):
    @nki.jit
    def light_sample_kernel(light_pos, light_axes, position, normal, u):
        slots = _slots(shapes, dtypes)
        nisa.dma_copy(dst=slots[0], src=light_pos.broadcast(0, 128))
        nisa.dma_copy(dst=slots[1], src=light_axes.broadcast(0, 128))
        nisa.dma_copy(dst=slots[2], src=position)
        nisa.dma_copy(dst=slots[3], src=normal)
        nisa.dma_copy(dst=slots[4], src=u)
        _environment.execute_ops(slots, ops)
        results = [nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm) for slot in outputs]
        for result, slot in zip(results, outputs, strict=True):
            nisa.dma_copy(dst=result, src=slots[slot])
        return tuple(results)

    return light_sample_kernel


def _pdf_function(shapes, dtypes, ops, outputs):
    slot, = outputs

    @nki.jit
    def light_pdf_kernel(light_pos, light_axes, origin, position, normal, light):
        slots = _slots(shapes, dtypes)
        nisa.dma_copy(dst=slots[0], src=light_pos.broadcast(0, 128))
        nisa.dma_copy(dst=slots[1], src=light_axes.broadcast(0, 128))
        nisa.dma_copy(dst=slots[2], src=origin)
        nisa.dma_copy(dst=slots[3], src=position)
        nisa.dma_copy(dst=slots[4], src=normal)
        nisa.dma_copy(dst=slots[5], src=light)
        _environment.execute_ops(slots, ops)
        pdf = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=pdf, src=slots[slot])
        return pdf

    return light_pdf_kernel


def _miss_function(shapes, dtypes, ops, outputs):
    slot, = outputs

    @nki.jit
    def light_miss_kernel(light_pos, light_axes, direction, bsdf_pdf, delta):
        slots = _slots(shapes, dtypes)
        nisa.dma_copy(dst=slots[0], src=light_pos.broadcast(0, 128))
        nisa.dma_copy(dst=slots[1], src=light_axes.broadcast(0, 128))
        nisa.dma_copy(dst=slots[2], src=direction)
        nisa.dma_copy(dst=slots[3], src=bsdf_pdf)
        nisa.dma_copy(dst=slots[4], src=delta)
        _environment.execute_ops(slots, ops)
        radiance = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=radiance, src=slots[slot])
        return radiance

    return light_miss_kernel


class _LightKernel(conv.Kernel):
    """A light kernel: per-environment light tables broadcast over the lanes of a group, then per-ray inputs.

    ``batches(d)`` reads ``d.nenv``, ``d.nray``, the tables ``(nenv, rows, N)`` and the per-ray arrays
    ``(nenv, nray, rows)`` named by ``reads``; each group holds up to 128 rays of one environment.
    """

    def _packed(self, d):
        tiles = [(env, start, min(_LANES, d.nray - start))
                 for env in range(d.nenv) for start in range(0, d.nray, _LANES)]
        for batch in batched(tiles, self.G):
            args = tuple(np.zeros(shape, np.float32) for shape in self.shapes)
            for group, (env, start, count) in enumerate(batch):
                for index, name in enumerate(self.reads):
                    value = getattr(d, name)
                    if index < _TABLES:
                        args[index][0, group] = value[env]
                    else:
                        args[index][:count, group, :, 0] = value[env, start:start + count]
            yield batch, args

    def batches(self, d):
        for _, args in self._packed(d):
            yield args


def _build(scene, G, binding, emitter, function):
    columns = max(len(scene.lights.kind), 1)  # light_miss allows N = 0: its tables keep one zero column
    cx = conv.Context(G)
    for index, name in enumerate(binding.reads):
        cx.fields[name] = cx.temp(_ROWS_OF[name], columns if index < _TABLES else 1)
    for name in binding.writes:
        cx.fields[name] = cx.temp(_ROWS_OF[name], 1)
    emitter(cx, scene)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in binding.writes)
    cx.instructions['DMA'] += len(binding.reads) + len(binding.writes)
    inputs = tuple((1, *shapes[index][1:]) if index < _TABLES else shapes[index]
                   for index in range(len(binding.reads)))
    return _LightKernel(binding.segment, binding.reads, binding.writes, G, cx.instructions, cx.peak,
                        function(shapes, dtypes, ops, outputs), inputs)


def _fit(builder, scene, tiles):
    """The kernel with the smallest power-of-two ``G >= tiles`` (at most ``_LARGEST_G``) that fits in SBUF."""
    G = 1
    while G < tiles and G < _LARGEST_G:
        G *= 2
    while True:
        try:
            return builder(scene, G)
        except conv.CapacityError as error:
            if G == 1:
                what = f'the {len(scene.lights.kind)} lights'
                if scene.environment is not None:
                    what += ' and the environment table (lower PathEnvironment.texels)'
                raise conv.CapacityError(f'pathtrace_light_sample: {what} do not fit in SBUF: {error}') from error
            G //= 2


def _launch(builder, scene, d, writes):
    """Run every batch through ``simulate_batch``; return ``{name: (nenv, nray, rows) float32}``."""
    result = {name: np.zeros((d.nenv, d.nray, _ROWS_OF[name]), np.float32) for name in writes}
    if not d.nenv * d.nray:
        return result
    kernel = _fit(builder, scene, d.nenv * -(-d.nray // _LANES))
    for batch, args in kernel._packed(d):
        outputs = kernel.simulate_batch(*args)
        if not isinstance(outputs, (tuple, list)):
            outputs = (outputs,)
        for name, output in zip(writes, outputs, strict=True):
            output = np.asarray(output, np.float32).reshape(_LANES, kernel.G, -1)
            for group, (env, start, count) in enumerate(batch):
                result[name][env, start:start + count] = output[:count, group]
    return result


def _float32(**arrays):
    for name, array in arrays.items():
        if array.dtype != np.float32:
            raise TypeError(f'pathtrace: the light kernels take float32 only; {name} is {array.dtype}')


def _tables(light_pos, light_axes):
    """Per-environment light tables laid out as ``(nenv, 3, N)`` and ``(nenv, 9, N)``."""
    nenv, count = light_pos.shape[:2]
    return (np.ascontiguousarray(light_pos.transpose(0, 2, 1)),
            np.ascontiguousarray(light_axes.reshape(nenv, count, 9).transpose(0, 2, 1)))


def light_sample(scene, light_pos, light_axes, position, normal, u, valid):
    """Sample one light per ray with the kernel; same arguments, checks and result as ``reference.light_sample``.

    Every array must be float32 (TypeError otherwise). Rays of each environment are packed 128 per group, ``G``
    groups per launch, each launch through ``simulate_batch`` (simulator, or a NeuronCore under the trainium
    device). Invalid lanes are zeroed on the host.
    """
    _, light_pos, light_axes, (position, normal, u), valid = _reference._inputs(
        scene, light_pos, light_axes, (('position', position, 3), ('normal', normal, 3), ('u', u, 4)), valid)
    _float32(light_pos=light_pos, light_axes=light_axes, position=position, normal=normal, u=u)
    nenv, nray = valid.shape
    pos_table, axes_table = _tables(light_pos, light_axes)
    d = SimpleNamespace(nenv=nenv, nray=nray, light_pos=pos_table, light_axes=axes_table, position=position,
                        normal=normal, u=u)
    out = _launch(build, scene, d, BINDING.writes)
    return _reference._finish(np.dtype(np.float32), valid, out['origin'], out['direction'], out['distance'][..., 0],
                              out['radiance'], out['pdf'][..., 0], out['delta'][..., 0] > 0.5,
                              out['castshadow'][..., 0] > 0.5)


def light_pdf(scene, light_pos, light_axes, origin, position, normal, light, valid):
    """Light pdf of hits with the kernel; same arguments, checks and result as ``reference.light_pdf``.

    Every floating array must be float32 (TypeError otherwise); ``light`` holds integer light indices. Packing
    and launches as ``light_sample``.
    """
    _, light_pos, light_axes, (origin, position, normal), valid = _reference._inputs(
        scene, light_pos, light_axes,
        (('origin', origin, 3), ('position', position, 3), ('normal', normal, 3)), valid)
    _float32(light_pos=light_pos, light_axes=light_axes, origin=origin, position=position, normal=normal)
    light = _reference._light_index(scene, light, valid)
    nenv, nray = valid.shape
    pos_table, axes_table = _tables(light_pos, light_axes)
    d = SimpleNamespace(nenv=nenv, nray=nray, light_pos=pos_table, light_axes=axes_table, origin=origin,
                        position=position, normal=normal, light=light[..., None].astype(np.float32))
    pdf = _launch(build_pdf, scene, d, PDF.writes)['pdf'][..., 0]
    return np.where(valid & (light >= 0), pdf, np.float32(0)).astype(np.float32)


def light_miss(scene, light_pos, light_axes, direction, bsdf_pdf, delta, valid, *, mis=True, camera=False,
               background=(0., 0., 0.)):
    """Light of escaping rays with the kernel; same arguments, checks and result as ``reference.light_miss``.

    Every floating array must be float32 (TypeError otherwise); ``delta`` is bool or 0/1 floats. A scene without
    lights is allowed. Rays of each environment are packed 128 per group, ``G`` groups per launch, each launch
    through ``simulate_batch`` (simulator, or a NeuronCore under the trainium device); the light tables are copied
    into every lane of a group. Invalid lanes are zeroed on the host. Returns float32 ``(nenv, nray, 3)``.
    """
    _, light_pos, light_axes, direction, bsdf_pdf, delta, valid, background = _reference._miss_inputs(
        scene, light_pos, light_axes, direction, bsdf_pdf, delta, valid, background)
    _float32(light_pos=light_pos, light_axes=light_axes, direction=direction, bsdf_pdf=bsdf_pdf)
    nenv, nray = valid.shape
    pos_table, axes_table = _tables(light_pos, light_axes)
    if not pos_table.shape[2]:
        pos_table = np.zeros((nenv, 3, 1), np.float32)
        axes_table = np.zeros((nenv, 9, 1), np.float32)
    d = SimpleNamespace(nenv=nenv, nray=nray, light_pos=pos_table, light_axes=axes_table, direction=direction,
                        bsdf_pdf=bsdf_pdf[..., None], delta=delta[..., None].astype(np.float32))

    def builder(scene, G):
        return build_miss(scene, G, mis=mis, camera=camera, background=background)

    radiance = _launch(builder, scene, d, MISS_LIGHT.writes)['radiance']
    return np.where(valid[..., None], radiance, np.float32(0)).astype(np.float32)
