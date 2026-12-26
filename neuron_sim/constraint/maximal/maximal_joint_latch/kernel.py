"""Single-row bilateral hinge/slide latch on standalone pair tensors."""

from math import pi, tau

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding

BINDING = Binding('maximal_joint_latch',
                  ('xpos', 'xquat', 'local_anchor', 'velocity', 'omega', 'inv_inertia', 'inv_mass', 'local_axis',
                   'hinge', 'lock', 'beta', 'dt', 'valid', 'was_locked', 'target', 'reset'),
                  ('locked', 'captured', 'target', 'coordinate', 'error', 'speed', 'response', 'impulse',
                   'velocity', 'omega', 'no_response'))
_FLAGS = ('hinge', 'lock', 'valid', 'was_locked', 'reset')


def _flag(cx, value):
    result = cx.temp(1, 1, nl.int32)
    cx.issue('copy', result, value)
    cx.release(value)
    return result


def _twist(cx, quat, axis, held, target):
    inverse = _math.emit_quat_inv(cx, quat.rows(0, 1))
    relative = _math.emit_quat_mul(cx, inverse, quat.rows(1, 1))
    cx.release(inverse)
    real = relative.cols(0)
    axial = _math.emit_dot3(cx, relative.cols(1, 3), axis)
    negative = cx.binary('lt', real, 0.)
    flipped = cx.binary('neg', axial)
    cx.issue('copy_if', axial, flipped, negative)
    magnitude = cx.binary('abs', real)
    _math._release(cx, relative, negative, flipped)
    angle = emit_atan2(cx, axial, magnitude)
    cx.issue('scale', angle, angle, 2.)
    half_turn = cx.binary('le', magnitude, 0.)
    boundary = cx.binary('fill', angle, pi)
    cx.issue('copy_if', angle, boundary, half_turn)
    _math._release(cx, axial, magnitude, half_turn)
    origin = cx.select(held, target, 0.)
    gap = cx.binary('sub', angle, origin)
    above = cx.binary('greater', gap, boundary)
    below = cx.binary('le', gap, -pi)
    upper = cx.binary('offset', angle, tau)
    lower = cx.binary('offset', angle, -tau)
    cx.issue('copy_if', angle, upper, below)
    cx.issue('copy_if', angle, lower, above)
    _math._release(cx, origin, gap, boundary, above, below, upper, lower)
    return angle


def _geometry(cx, xpos, xquat, local_anchor, local_axis, hinge):
    axis = _math.emit_rotate(cx, local_axis, xquat.rows(0, 1))
    arms = _math.emit_rotate(cx, local_anchor, xquat)
    reach = cx.binary('sub', xpos.rows(1, 1), xpos.rows(0, 1))
    cx.issue('add', reach, reach, arms.rows(1, 1))
    delta = cx.binary('sub', reach, arms.rows(0, 1))
    slide = _math.emit_dot3(cx, axis, delta)
    cx.release(delta)
    mask = _math._join(cx, hinge, hinge, hinge)
    angular = cx.temp(2, 3)
    for side, arm in enumerate((reach, arms.rows(1, 1))):
        moment = _math.emit_cross(cx, arm, axis)
        cx.issue('copy_if', moment, axis, mask)
        cx.issue('neg' if side == 0 else 'copy', angular.rows(side, 1), moment)
        cx.release(moment)
    zero = cx.binary('fill', axis, 0.)
    cx.issue('copy_if', axis, zero, mask)
    _math._release(cx, zero, mask, arms, reach)
    return slide, axis, angular


def _add_pair(cx, total, terms):
    pair = cx.binary('add', terms.rows(0, 1), terms.rows(1, 1))
    cx.issue('add', total, total, pair)
    _math._release(cx, pair, terms)


def _impulse(cx, locked, response, speed, beta, error, dt):
    zero = cx.binary('fill', response, 0.)
    positive = cx.binary('greater', response, zero)
    solve = cx.select(locked, positive, 0.)
    _math._release(cx, zero, positive)
    no_response = cx.binary('le', solve, 0.)
    safe_dt = cx.select(solve, dt, 1.)
    safe_response = cx.select(solve, response, 1.)
    drift = cx.binary('mul', beta, error)
    bias = emit_div(cx, drift, safe_dt)
    cx.issue('neg', bias, bias)
    cx.issue('sub', bias, bias, speed)
    candidate = emit_div(cx, bias, safe_response)
    impulse = cx.select(solve, candidate, 0.)
    _math._release(cx, solve, safe_dt, safe_response, drift, bias, candidate)
    return impulse, no_response


def _apply(cx, initial, change):
    magnitude = cx.binary('abs', change)
    unchanged = cx.binary('le', magnitude, 0.)
    cx.issue('add', change, initial, change)
    cx.issue('copy_if', change, initial, unchanged)
    _math._release(cx, magnitude, unchanged)


def emit(cx, xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
         lock, beta, dt, valid, was_locked, target, reset):
    """Borrow the sixteen input tiles and return owned tiles in Binding order."""
    request = cx.binary('copy', lock)
    locked = cx.select(valid, request, 0.)
    cx.release(request)
    previous = cx.select(was_locked, locked, 0.)
    forgotten = cx.select(reset, previous, 0.)
    held = cx.binary('sub', previous, forgotten)
    captured = cx.binary('sub', locked, held)
    _math._release(cx, previous, forgotten)
    twist = _twist(cx, xquat, local_axis, held, target)
    slide, linear, angular = _geometry(cx, xpos, xquat, local_anchor, local_axis, hinge)
    coordinate = cx.select(hinge, twist, slide)
    sampled = cx.select(captured, coordinate, 0.)
    updated = cx.select(held, target, sampled)
    gap = cx.binary('sub', coordinate, updated)
    error = cx.select(held, gap, 0.)
    _math._release(cx, held, gap, sampled, twist, slide)

    spin = _math.emit_mat_vec(cx, inv_inertia, angular)
    relative = cx.binary('sub', velocity.rows(1, 1), velocity.rows(0, 1))
    speed = _math.emit_dot3(cx, linear, relative)
    _add_pair(cx, speed, _math.emit_dot3(cx, angular, omega))
    response = _math.emit_dot3(cx, linear, linear)
    mass = cx.binary('add', inv_mass.rows(0, 1), inv_mass.rows(1, 1))
    cx.issue('mul', response, response, mass)
    _add_pair(cx, response, _math.emit_dot3(cx, angular, spin))
    _math._release(cx, mass, relative, angular)
    impulse, no_response = _impulse(cx, locked, response, speed, beta, error, dt)

    push = _math._scale(cx, impulse, linear)
    move = cx.temp(2, 3)
    for side in range(2):
        for col in range(3):
            cx.issue('mul', move.rows(side, 1).cols(col), inv_mass.rows(side, 1), push.cols(col))
    cx.issue('neg', move.rows(0, 1), move.rows(0, 1))
    for col in range(3):
        cx.issue('mul_rows', spin.cols(col), spin.cols(col), impulse)
    _math._release(cx, push, linear)
    _apply(cx, velocity, move)
    _apply(cx, omega, spin)
    return (_flag(cx, locked), _flag(cx, captured), updated, coordinate, error, speed, response, impulse,
            move, spin, _flag(cx, no_response))


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    layout = ((2, 3), (2, 4), (2, 3), (2, 3), (2, 3), (2, 9), (2, 1), (1, 3)) + ((1, 1),) * 8
    inputs = [cx.temp(rows, width, nl.int32 if name in _FLAGS else nl.float32)
              for name, (rows, width) in zip(BINDING.reads, layout, strict=True)]
    results = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(results)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
               lock, beta, dt, valid, was_locked, target, reset):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
                lock, beta, dt, valid, was_locked, target, reset)
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _conv.execute_ops(slots, ops)
        outputs = []
        for index in results:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    physical = tuple(np.int32 if name in _FLAGS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], physical)
