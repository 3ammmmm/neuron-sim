"""Bilateral point-on-plane projection on independent maximal-coordinate pairs."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'max_point_plane',
    ('xpos', 'xquat', 'local_anchor', 'velocity', 'omega', 'inv_inertia', 'inv_mass',
     'local_normal', 'beta', 'dt', 'valid'),
    ('anchors', 'normal', 'distance', 'angular', 'speed', 'response', 'impulse', 'velocity', 'omega',
     'no_response', 'xpos', 'xquat'),
)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))
_INPUTS = ((2, 3), (2, 4), (2, 3), (2, 3), (2, 3), (2, 9), (2, 1), (1, 3), (1, 1), (1, 1), (1, 1))


def bind(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_normal, beta, dt, valid):
    """Bind the reference's arrays to standalone tensor ports; no host-side geometry."""
    count = len(xpos)
    bodies = (xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass)
    for value, tail in zip(bodies, ((2, 3), (2, 4), (2, 3), (2, 3), (2, 3), (2, 3, 3), (2,)), strict=True):
        if value.shape != (count, *tail) or value.dtype != np.float32:
            raise ValueError(f'expected float32 body field with shape {(count, *tail)}')
    normal = np.broadcast_to(np.asarray(local_normal, np.float32), (count, 3))
    beta, dt = (np.broadcast_to(np.asarray(value, np.float32), (count,)) for value in (beta, dt))
    valid = np.broadcast_to(valid, (count,))
    if valid.dtype != np.bool_ or not all(step > 0 for step in dt[valid]):
        raise ValueError('expected boolean valid and positive dt for participating pairs')
    return _Data(count, np.float32, *bodies, normal, beta, dt, valid,
                 anchors=np.empty_like(xpos), normal=np.empty_like(normal), distance=np.empty_like(dt),
                 angular=np.empty_like(xpos), speed=np.empty_like(dt), response=np.empty_like(dt),
                 impulse=np.empty_like(dt), no_response=np.empty_like(valid))


def _sum_pair(cx, pair):
    return cx.binary('add', pair.rows(0, 1), pair.rows(1, 1))


def _divide(cx, numerator, denominator, solve):
    safe = cx.select(solve, denominator, 1.)
    inverse = emit_recip(cx, safe)
    cx.issue('mul', numerator, numerator, inverse)
    _math._release(cx, safe, inverse)


def _solve(cx, speed, distance, response, beta, dt, valid):
    zero = cx.binary('fill', response, 0.)
    positive = cx.binary('greater', response, zero)
    solve = cx.select(valid, positive, zero)
    disabled = cx.temp(1, 1, nl.int32)
    cx.issue('lt', disabled, solve, 1.)
    _math._release(cx, zero, positive)
    bias = cx.binary('mul', beta, distance)
    _divide(cx, bias, dt, solve)
    rhs = cx.binary('neg', speed)
    cx.issue('sub', rhs, rhs, bias)
    cx.release(bias)
    _divide(cx, rhs, response, solve)
    impulse = cx.select(solve, rhs, 0.)
    _math._release(cx, solve, rhs)
    return impulse, disabled


def _commit(cx, base, delta):
    magnitude = cx.binary('abs', delta)
    unchanged = cx.binary('le', magnitude, 0.)
    result = cx.binary('add', base, delta)
    cx.issue('copy_if', result, base, unchanged)
    _math._release(cx, magnitude, unchanged, delta)
    return result


def emit(cx, xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_normal, beta, dt, valid):
    """Return diagnostics and projected state; this velocity row does not integrate poses."""
    normal = _math.emit_rotate(cx, local_normal, xquat.rows(0, 1))
    arm = _math.emit_rotate(cx, local_anchor, xquat)
    anchors = cx.binary('add', xpos, arm)
    reach = cx.binary('sub', xpos.rows(1, 1), xpos.rows(0, 1))
    cx.issue('add', reach, reach, arm.rows(1, 1))
    gap = cx.binary('sub', reach, arm.rows(0, 1))
    distance = _math.emit_dot3(cx, normal, gap)
    angular = cx.temp(2, 3)
    plane = _math.emit_cross(cx, normal, reach)
    point = _math.emit_cross(cx, arm.rows(1, 1), normal)
    cx.issue('copy', angular.rows(0, 1), plane)
    cx.issue('copy', angular.rows(1, 1), point)
    _math._release(cx, plane, point, gap, reach, arm)

    relative = cx.binary('sub', velocity.rows(1, 1), velocity.rows(0, 1))
    speed = _math.emit_dot3(cx, normal, relative)
    spin = _math.emit_mat_vec(cx, inv_inertia, angular)
    response = _math.emit_dot3(cx, normal, normal)
    mass = _sum_pair(cx, inv_mass)
    cx.issue('mul', response, response, mass)
    _math._release(cx, relative, mass)
    for target, vector in ((speed, omega), (response, spin)):
        terms = _math.emit_dot3(cx, angular, vector)
        total = _sum_pair(cx, terms)
        cx.issue('add', target, target, total)
        _math._release(cx, terms, total)

    impulse, disabled = _solve(cx, speed, distance, response, beta, dt, valid)
    change = cx.binary('mul_rows', inv_mass, impulse)
    cx.issue('neg', change.rows(0, 1), change.rows(0, 1))
    linear = cx.temp(2, 3)
    for axis in range(3):
        cx.issue('mul_rows', linear.cols(axis), change, normal.cols(axis))
        cx.issue('mul_rows', spin.cols(axis), spin.cols(axis), impulse)
    cx.release(change)
    updated = _commit(cx, velocity, linear)
    rotated = _commit(cx, omega, spin)
    return anchors, normal, distance, angular, speed, response, impulse, updated, rotated, disabled, xpos, xquat


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = tuple(cx.temp(*shape, nl.int32 if name == 'valid' else nl.float32)
                   for name, shape in zip(BINDING.reads, _INPUTS, strict=True))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_normal, beta, dt, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass,
                                        local_normal, beta, dt, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * (len(inputs) - 1) + (np.int32,))
