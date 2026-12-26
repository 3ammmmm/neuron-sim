"""Resident thermal dihedrals for a fixed, ordered ABC/BAD cloth topology."""

from math import pi, tau
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_trig import _shift_if, emit_atan2
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothThermalBend(NamedTuple):
    rest_angle: np.ndarray
    curvature: np.ndarray
    thermal_angle: np.ndarray
    target_angle: np.ndarray
    angle: np.ndarray
    moment: np.ndarray
    energy: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_thermal_bend', ('reference', 'position', 'temperature_top', 'temperature_bottom',
                                        'thickness', 'alpha_warp', 'alpha_weft', 'rest_angle', 'stiffness',
                                        'fixed', 'active'), ClothThermalBend._fields)


def _inverse(cx, value, valid):
    return emit_recip_or(cx, value, valid, 0., seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _principal(cx, value):
    """Fold one turn in either direction, mapping both endpoints to +pi."""
    _shift_if(cx, value, 'le', -pi, tau)
    half = cx.binary('fill', value, pi)
    above = cx.binary('greater', value, half)
    reduced = cx.binary('offset', value, -tau)
    cx.issue('copy_if', value, reduced, above)
    _release(cx, half, above, reduced)


def _target(cx, history, thermal, valid):
    """Binary remainder with the float32 period, including multi-turn histories."""
    total = cx.binary('add', history, thermal)
    safe = cx.select(valid, total, 0.)
    cx.release(total)
    negative = cx.binary('signbit', safe)
    result = cx.binary('abs', safe)
    cx.release(safe)
    for exponent in range(125, -1, -1):
        period = tau * 2.**exponent
        _shift_if(cx, result, 'ge', period, -period)
    flipped = cx.binary('neg', result)
    cx.issue('copy_if', result, flipped, negative)
    _release(cx, flipped, negative)
    _principal(cx, result)
    return result


def _geometry(cx, points, hinges, valid, *, planar=False):
    start, end, left, right = (gather_static(cx, points, indices) for indices in hinges.T)
    edge = cx.binary('sub', end, start)
    sides = cx.binary('sub', left, start), cx.binary('sub', right, end)
    if not planar:
        cx.issue('sub', right, right, start)
    _release(cx, left, start, end)
    length = _norm(cx, edge)
    normals = emit_cross(cx, edge, sides[0]), emit_cross(cx, sides[1], edge)
    areas = tuple(cx.binary('abs', normal.cols(2)) if planar else _norm(cx, normal) for normal in normals)
    for area, side in zip(areas, sides, strict=True):
        span = _norm(cx, side)
        cutoff = cx.binary('scale', length, 2.**-23)
        cx.issue('mul', cutoff, cutoff, span)
        good = cx.binary('greater', area, cutoff)
        cx.issue('mul', valid, valid, good)
        _release(cx, span, cutoff, good)
    if planar:
        cx.release(right)
    else:
        cx.release(sides[1])
        sides = sides[0], right
        for vector in (edge, *sides, *normals):
            for col in range(3):
                safe = cx.select(valid, vector.cols(col), 0.)
                cx.issue('copy', vector.cols(col), safe)
                cx.release(safe)
    return edge, sides, length, normals, areas


def _thermal(cx, hinges, valid):
    fields = cx.fields
    uv = fields['reference']
    zero = cx.binary('fill', uv.cols(0), 0.)
    flat = _join(cx, uv, zero)
    edge, sides, length, normals, areas = _geometry(cx, flat, hinges, valid, planar=True)
    _release(cx, zero, flat, *sides, *normals)
    bad = _bad_material(cx, valid)
    cx.issue('sub', valid, valid, bad)
    inverse = _inverse(cx, length, valid)
    direction = _scale(cx, inverse, edge)
    _release(cx, inverse, edge)
    cx.issue('mul', direction, direction, direction)
    alpha = cx.binary('mul', direction.cols(1), fields['alpha_warp'])
    weft = cx.binary('mul', direction.cols(0), fields['alpha_weft'])
    cx.issue('add', alpha, alpha, weft)
    _release(cx, direction, weft)
    cx.issue('scale', length, length, 3.)
    factor = _inverse(cx, length, valid)
    cx.release(length)
    delta = cx.binary('sub', fields['temperature_top'], fields['temperature_bottom'])
    start, end, left, right = (gather_static(cx, delta, indices) for indices in hinges.T)
    cx.issue('add', start, start, end)
    _release(cx, delta, end)
    for tip, area in zip((left, right), areas, strict=True):
        cx.issue('mul', area, area, factor)
        cx.issue('add', tip, start, tip)
        cx.issue('scale', tip, tip, 1. / 3.)
        cx.issue('mul', tip, tip, area)
    _release(cx, start, factor)
    cx.issue('add', left, left, right)
    cx.issue('mul', left, left, alpha)
    depth = _inverse(cx, fields['thickness'], valid)
    cx.issue('mul', left, left, depth)
    _release(cx, right, alpha, depth)
    width = cx.binary('add', *areas)
    _release(cx, *areas)
    inv_width = _inverse(cx, width, valid)
    curvature = cx.binary('mul', left, inv_width)
    _release(cx, width, inv_width)
    return curvature, left, bad


def _assemble(cx, hinges, forces):
    nodes = cx.binary('fill', cx.fields['position'], 0.)
    for row, indices in enumerate(hinges):
        for index, force in zip(indices, forces, strict=True):
            dest = nodes.rows(int(index), 1)
            cx.issue('add', dest, dest, force.rows(row, 1))
    reaction = cx.binary('fill', nodes, 0.)
    opposite = cx.binary('neg', nodes)
    for col in range(3):
        cx.issue('copy_if', reaction.cols(col), opposite.cols(col), cx.fields['fixed'])
    cx.release(opposite)
    return _join(cx, *forces), nodes, reaction


def _bad_material(cx, enabled):
    """Report invalid material only on active, reference-paired rows."""
    good = cx.binary('ge', cx.fields['stiffness'], 0.)
    positive = cx.binary('ge', cx.fields['thickness'], 2.**-149)
    cx.issue('mul', good, good, positive)
    cx.release(positive)
    for name in ('thickness', 'alpha_warp', 'alpha_weft', 'rest_angle', 'stiffness'):
        magnitude = cx.binary('abs', cx.fields[name])
        finite = cx.binary('lt', magnitude, float('inf'))
        cx.issue('mul', good, good, finite)
        _release(cx, magnitude, finite)
    bad = cx.binary('greater', enabled, good)
    cx.release(good)
    return bad


def emit(cx, hinges):
    """Borrow the input fields and return eleven resident output tiles."""
    fields = cx.fields
    history = fields['rest_angle']
    valid = cx.binary('copy', fields['active'])
    curvature, thermal, bad = _thermal(cx, hinges, valid)
    edge, sides, length, normals, areas = _geometry(cx, fields['position'], hinges, valid)
    curve_out = cx.select(valid, curvature, 0.)
    heat_out = cx.select(valid, thermal, 0.)
    _release(cx, curvature, thermal)
    target = _target(cx, history, heat_out, valid)
    inv_length = _inverse(cx, length, valid)
    axis = _scale(cx, inv_length, edge)
    cx.release(edge)
    inverses = tuple(_inverse(cx, area, valid) for area in areas)
    _release(cx, *areas)
    units = tuple(_scale(cx, inv, normal) for inv, normal in zip(inverses, normals, strict=True))
    _release(cx, *normals)
    cross = emit_cross(cx, *units)
    sine = emit_dot3(cx, axis, cross)
    cosine = emit_dot3(cx, *units)
    safe_cos = cx.select(valid, cosine, 1.)
    angle = emit_atan2(cx, sine, safe_cos)
    _release(cx, cross, sine, cosine, safe_cos)
    _principal(cx, angle)
    error = cx.binary('sub', angle, target)
    _principal(cx, error)
    spring = cx.select(valid, fields['stiffness'], 0.)
    torque = cx.binary('mul', spring, error)
    moment = cx.binary('neg', torque)
    energy = cx.binary('scale', torque, 0.5)
    cx.issue('mul', energy, energy, error)
    _release(cx, spring, error)
    safe_length = cx.select(valid, length, 1.)
    cx.issue('mul', torque, torque, safe_length)
    _release(cx, length, safe_length)
    opposite, weighted = [], []
    for side, unit, inverse in zip(sides, units, inverses, strict=True):
        fraction = emit_dot3(cx, side, axis)
        cx.issue('mul', fraction, fraction, inv_length)
        cx.issue('mul', inverse, torque, inverse)
        force = _scale(cx, inverse, unit)
        opposite.append(force)
        weighted.append(_scale(cx, fraction, force))
        _release(cx, fraction, side, unit, inverse)
    _release(cx, torque, inv_length, axis)
    end = cx.binary('add', *weighted)
    _release(cx, *weighted)
    cx.issue('neg', end, end)
    start = cx.binary('add', *opposite)
    cx.issue('neg', start, start)
    cx.issue('sub', start, start, end)
    force, nodes, reaction = _assemble(cx, hinges, (start, end, *opposite))
    _release(cx, start, end, *opposite)
    mask = cx.temp(len(hinges), 1, nl.int32)
    failure = cx.binary('fill', valid, -1.)
    cx.issue('copy_if', valid, failure, bad)
    _release(cx, failure, bad)
    cx.issue('copy', mask, valid)
    cx.release(valid)
    return history, curve_out, heat_out, target, angle, moment, energy, force, nodes, reaction, mask


def build(nvertex, hinges, G=1):
    hinges = np.asarray(hinges)
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu' or not len(hinges):
        raise ValueError('expected nonempty integer hinges (hinge, 4)')
    if any(not 0 <= int(index) < nvertex for index in hinges.flat):
        raise IndexError('hinge vertex out of bounds')
    cx = Context(G)
    sizes = [(nvertex, 2), (nvertex, 3), (nvertex, 1), (nvertex, 1), *[(len(hinges), 1)] * 5,
             (nvertex, 1), (len(hinges), 1)]
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in ('active', 'fixed') else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, hinges))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(reference, position, temperature_top, temperature_bottom, thickness, alpha_warp, alpha_weft,
               rest_angle, stiffness, fixed, active):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        inputs = (reference, position, temperature_top, temperature_bottom, thickness, alpha_warp, alpha_weft,
                  rest_angle, stiffness, fixed, active)
        for idx, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(sizes)], (np.float32,) * 9 + (np.int32,) * 2)


def cloth_thermal_bend(reference, position, hinges, temperature_top, temperature_bottom,
                       thickness, alpha_warp, alpha_weft, rest_angle=0., stiffness=1., fixed=False, active=True,
                       *, G=1, launch=None):
    """Run physical batches; launch(program, *inputs) defaults to the NKI simulator."""
    if position.ndim != 3 or position.shape[-1] != 3 or reference.shape != (position.shape[1], 2):
        raise ValueError('expected positions (env, vertex, 3) and reference (vertex, 2)')
    if temperature_top.shape != position.shape[:2] or temperature_bottom.shape != position.shape[:2]:
        raise ValueError('expected nodal surface temperatures')
    if any(value.dtype != np.float32 for value in (reference, position, temperature_top, temperature_bottom)):
        raise TypeError('expected float32 inputs')
    nenv, nvertex = position.shape[:2]
    hinges = np.asarray(hinges)
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinges (hinge, 4)')
    shape = nenv, len(hinges)
    fixed, active = np.broadcast_to(fixed, position.shape[:2]), np.broadcast_to(active, shape)
    if fixed.dtype != np.bool_ or active.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    materials = [np.broadcast_to(np.asarray(value, np.float32), shape)
                 for value in (thickness, alpha_warp, alpha_weft, rest_angle, stiffness)]
    inputs = (np.broadcast_to(reference, (nenv, nvertex, 2)), position, temperature_top, temperature_bottom,
              *materials, fixed, active)
    data = SimpleNamespace(nenv=nenv, **dict(zip(BINDING.reads, inputs, strict=True)))
    shapes = [shape] * 7 + [(*shape, 4, 3), position.shape, position.shape, shape]
    results = [np.zeros(size, np.float32) for size in shapes[:-1]] + [np.zeros(shape, bool)]
    if len(hinges):
        program = build(nvertex, hinges, G)
        for batch, args in enumerate(program.batches(data)):
            values = program.simulate_batch(*args) if launch is None else launch(program, *args)
            if (values[-1] < 0).any():
                raise ValueError('expected finite materials, positive thickness and nonnegative stiffness')
            offset = batch * 128 * G
            for result, value in zip(results, values, strict=True):
                dest = result[offset:offset + 128 * G]
                dest[:] = value.reshape(128 * G, *dest.shape[1:])[:len(dest)]
    return ClothThermalBend(*results)
