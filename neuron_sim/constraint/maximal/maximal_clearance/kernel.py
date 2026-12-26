"""Runtime distance stops between two world-space rigid body anchors."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_div, emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class ClearanceResult(NamedTuple):
    anchors: np.ndarray
    axis: np.ndarray
    distance: np.ndarray
    speed: np.ndarray
    gap: np.ndarray
    active: np.ndarray
    effective_mass: np.ndarray
    no_response: np.ndarray
    impulse: np.ndarray
    force: np.ndarray
    torque: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray


BINDING = Binding('maximal_clearance', ('xpos', 'xquat', 'local_anchor', 'velocity', 'omega', 'inv_inertia',
                                        'inv_mass', 'limits', 'dt', 'compliance', 'damping', 'valid'),
                  ClearanceResult._fields)
_Pair = make_data_class(tuple(dict.fromkeys(BINDING.reads + BINDING.writes)))
_SHAPES = ((2, 3), (2, 4), (2, 3), (2, 3), (2, 3), (2, 9), (2, 1), (2, 1), (1, 1), (2, 1), (2, 1), (1, 1))


def _pair(cx, first, second):
    result = cx.temp(2, first.shape[1])
    cx.issue('copy', result.rows(0, 1), first)
    cx.issue('copy', result.rows(1, 1), second)
    return result


def _difference(cx, pair):
    return cx.binary('sub', pair.rows(1, 1), pair.rows(0, 1))


def _choose(cx, mask, value, fallback):
    result = cx.temp(*value.shape)
    if isinstance(fallback, _conv.Tile):
        cx.issue('copy', result, fallback)
    else:
        cx.issue('fill', result, result, fallback)
    for col in range(value.shape[1]):
        cx.issue('copy_if', result.cols(col), value.cols(col), mask)
    return result


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _geometry(cx, anchors, zero):
    """For axial motion the distance and direction are just magnitude and sign."""
    delta = _difference(cx, anchors)
    square = _math.emit_dot3(cx, delta, delta)
    separated = cx.binary('greater', square, zero)
    inverse = emit_rsqrt(cx, cx.select(separated, square, 1.))
    distance = cx.binary('mul', square, inverse)
    axis = _math._scale(cx, inverse, delta)
    magnitude = cx.binary('abs', delta)
    nonzero = cx.binary('greater', magnitude, cx.binary('fill', delta, 0.))
    count, length = cx.temp(1, 1), cx.temp(1, 1)
    cx.issue('sum_cols', count, nonzero)
    cx.issue('sum_cols', length, magnitude)
    axial = cx.binary('mul', separated, cx.binary('le', count, 1.))
    cx.issue('copy_if', distance, length, axial)
    signs = cx.select(cx.binary('signbit', delta), cx.binary('neg', nonzero), nonzero)
    axis = _choose(cx, axial, signs, axis)
    axis = _choose(cx, separated, axis, 0.)
    return distance, axis, separated


def _solve(cx, separated, response, zero):
    fields = cx.fields
    distance, speed, step = fields['distance'], fields['speed'], fields['dt']
    lower, upper = fields['limits'].rows(0, 1), fields['limits'].rows(1, 1)
    gap = _pair(cx, cx.binary('sub', distance, lower), cx.binary('sub', upper, distance))
    possible = cx.binary('mul', separated, cx.binary('greater', response, zero))
    enabled = cx.select(fields['valid'], possible, 0.)
    active = cx.binary('mul_rows', cx.binary('le', gap, 0.), enabled)
    count = cx.binary('add', active.rows(0, 1), active.rows(1, 1))
    responsive = cx.binary('greater', count, zero)
    fields['active'] = cx.temp(2, 1, nl.int32)
    fields['no_response'] = cx.temp(1, 1, nl.int32)
    cx.issue('ge', fields['active'], active, 1.)
    cx.issue('le', fields['no_response'], count, 0.)
    fields['gap'] = gap
    fields['effective_mass'] = emit_recip_or(cx, response, responsive, 0., seed=_vector_recip, steps=0)
    scale = cx.binary('mul', fields['compliance'], fields['damping'])
    steps = _pair(cx, step, step)
    cx.issue('add', scale, scale, steps)
    inward = _pair(cx, cx.binary('neg', speed), speed)
    drive = cx.binary('sub', cx.binary('mul', scale, inward), gap)
    soft = cx.binary('mul_rows', fields['compliance'], emit_recip(cx, step, seed=_vector_recip, steps=0))
    denominator = cx.binary('add', soft, cx.binary('mul_rows', scale, response))
    loaded = cx.binary('mul', active, cx.binary('greater', drive, _pair(cx, zero, zero)))
    load = emit_div(cx, cx.select(loaded, drive, 0.), cx.select(loaded, denominator, 1.), seed=_vector_recip, steps=0)
    return cx.binary('sub', load.rows(0, 1), load.rows(1, 1))


def _advance(cx, linear, spin, arm, zero):
    fields = cx.fields
    impulse, step = fields['impulse'], fields['dt']
    push = _pair(cx, impulse, impulse)
    loaded = cx.binary('greater', cx.binary('abs', push), _pair(cx, zero, zero))
    magnitude = emit_div(cx, impulse, step, seed=_vector_recip, steps=0)
    force = _math._scale(cx, _pair(cx, magnitude, magnitude), linear)
    fields['force'] = _choose(cx, loaded, force, 0.)
    fields['torque'] = _choose(cx, loaded, _math.emit_cross(cx, arm, force), 0.)
    inertia = cx.binary('abs', fields['inv_inertia'])
    total = cx.temp(2, 1)
    cx.issue('sum_cols', total, inertia)
    cx.issue('add', total, total, fields['inv_mass'])
    moving = cx.binary('greater', total, _pair(cx, zero, zero))
    update = cx.binary('mul', moving, loaded)
    for name, direction in (('velocity', _math._scale(cx, fields['inv_mass'], linear)), ('omega', spin)):
        changed = _math.emit_scale_add(cx, fields[name], push, direction)
        fields[name] = _choose(cx, update, changed, fields[name])
    steps = _pair(cx, step, step)
    position = _math.emit_scale_add(cx, fields['xpos'], steps, fields['velocity'])
    fields['xpos'] = _choose(cx, moving, position, fields['xpos'])
    axis, rate = emit_normalize3(cx, fields['omega'])
    rotation = _math.emit_axis_angle_to_quat(cx, axis, cx.binary('mul', steps, rate))
    orientation = _math._normalize_quat(cx, _math.emit_quat_mul(cx, rotation, fields['xquat']))
    fields['xquat'] = _choose(cx, moving, orientation, fields['xquat'])


def emit(cx, model=None, constants=()):
    fields = cx.fields
    zero = cx.binary('fill', fields['dt'], 0.)
    arm = _math.emit_rotate(cx, fields['local_anchor'], fields['xquat'])
    fields['anchors'] = cx.binary('add', fields['xpos'], arm)
    distance, axis, separated = _geometry(cx, fields['anchors'], zero)
    points = cx.binary('add', fields['velocity'], _math.emit_cross(cx, fields['omega'], arm))
    fields.update(distance=distance, axis=axis, speed=_math.emit_dot3(cx, axis, _difference(cx, points)))
    linear = _pair(cx, cx.binary('neg', axis), axis)
    angular = _math.emit_cross(cx, arm, linear)
    spin = _math.emit_mat_vec(cx, fields['inv_inertia'], angular)
    products = cx.binary('mul', angular, spin)
    rotational = cx.binary('copy', products.rows(0, 1).cols(0))
    for index in range(1, 6):
        cx.issue('add', rotational, rotational, products.rows(index // 3, 1).cols(index % 3))
    mass = fields['inv_mass']
    response = cx.binary('add', rotational, cx.binary('add', mass.rows(0, 1), mass.rows(1, 1)))
    fields['impulse'] = _solve(cx, separated, response, zero)
    _advance(cx, linear, spin, arm, zero)


def build(m=None, G=1):
    cx = _conv.Context(G)
    for name, shape in zip(BINDING.reads, _SHAPES, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name == 'valid' else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, limits, dt,
               compliance, damping, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, limits, dt,
                  compliance, damping, valid)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)], (np.float32,) * 11 + (np.int32,))


def _data(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, limits, dt,
          compliance=0, damping=0, valid=True):
    count = len(xpos)
    batch = (count, 2)
    if any(value.dtype != np.float32 for value in (xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass)):
        raise ValueError('expected matching float32 inputs')
    if (xpos.shape != batch + (3,) or velocity.shape != xpos.shape or omega.shape != xpos.shape
            or xquat.shape != batch + (4,) or inv_mass.shape != batch or inv_inertia.shape != batch + (3, 3)):
        raise ValueError('expected two bodies per environment')
    local_anchor = np.broadcast_to(local_anchor, xpos.shape)
    limits, compliance, damping = (np.broadcast_to(np.asarray(value, np.float32), batch)
                                   for value in (limits, compliance, damping))
    dt = np.broadcast_to(np.asarray(dt, np.float32), (count,))
    valid = np.broadcast_to(valid, (count,))
    if valid.dtype != np.bool_ or not all(dt > 0) or not all(inv_mass.ravel() >= 0):
        raise ValueError('expected boolean valid, positive dt and nonnegative inverse mass')
    if not all((limits[:, 0] >= 0) & (limits[:, 0] <= limits[:, 1])):
        raise ValueError('expected ordered nonnegative distances')
    if not all(compliance.ravel() >= 0) or not all(damping.ravel() >= 0):
        raise ValueError('expected nonnegative compliance and damping')
    return _Pair(count, xpos.dtype, xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass,
                 limits, dt, compliance, damping, valid, np.empty_like(xpos), np.empty_like(xpos[:, 0]),
                 np.empty_like(dt), np.empty_like(dt), np.empty_like(limits), np.empty(batch, bool),
                 np.empty_like(dt), np.empty_like(valid), np.empty_like(dt), np.empty_like(xpos), np.empty_like(xpos))


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, limits, dt,
        compliance=0, damping=0, valid=True) -> ClearanceResult:
    data = _data(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, limits, dt,
                 compliance, damping, valid)
    result = build().simulate(data)
    return ClearanceResult(*(getattr(result, name) for name in BINDING.writes))
