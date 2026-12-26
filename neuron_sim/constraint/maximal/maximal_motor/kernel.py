"""One resident projected motor update per maximal-coordinate pair."""

from math import pi

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_atan2, emit_sincos
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_motor', (
    'xpos', 'xquat', 'local_anchor', 'velocity', 'omega', 'inv_inertia', 'inv_mass', 'local_axis',
    'hinge', 'limits', 'reference', 'target_speed', 'max_force', 'dt', 'valid', 'impulse',
), ('coordinate', 'speed', 'active', 'response', 'budget', 'impulse', 'delta', 'work',
    'velocity', 'omega', 'no_response'))


def _twist(cx, quat, axis, reference):
    inverse = _math.emit_quat_inv(cx, quat.rows(0, 1))
    relative = _math.emit_quat_mul(cx, inverse, quat.rows(1, 1))
    cx.release(inverse)
    axial = emit_dot3(cx, relative.cols(1, 3), axis)
    half = cx.binary('scale', reference, .5)
    sine, cosine = emit_sincos(cx, half)
    cx.release(half)
    real = cx.binary('mul', relative.cols(0), cosine)
    term = cx.binary('mul', axial, sine)
    cx.issue('add', real, real, term)
    imag = cx.binary('mul', axial, cosine)
    cx.issue('mul', term, relative.cols(0), sine)
    cx.issue('sub', imag, imag, term)
    _release(cx, relative, axial, sine, cosine, term)
    negative = cx.binary('lt', real, 0.)
    flipped = cx.binary('neg', imag)
    cx.issue('copy_if', imag, flipped, negative)
    _release(cx, negative, flipped)
    cx.issue('abs', real, real)
    angle = emit_atan2(cx, imag, real)
    cx.issue('scale', angle, angle, 2.)
    zero = cx.binary('le', real, 0.)
    cx.issue('fill', imag, imag, pi)
    cx.issue('copy_if', angle, imag, zero)
    _release(cx, real, imag, zero)
    return angle


def _limits(cx, hinge, reference, twist, slide, limits, valid):
    offset = cx.select(hinge, twist, slide)
    origin = cx.select(hinge, reference, 0.)
    coordinate = cx.binary('add', origin, offset)
    active = cx.temp(1, 2, nl.int32)
    for side in range(2):
        bound = cx.binary('sub', limits.cols(side), origin)
        outside = cx.binary('greater', offset, bound) if not side else cx.binary('greater', bound, offset)
        flag = cx.binary('le', outside, 0.)
        enabled = cx.select(valid, flag, 0.)
        cx.issue('copy', active.cols(side), enabled)
        _release(cx, bound, outside, flag, enabled)
    _release(cx, offset, origin)
    return coordinate, active


def _jacobian(cx, axis, reach, arm, hinge):
    linear = cx.binary('copy', axis)
    zero = cx.binary('fill', hinge, 0.)
    torque = cx.temp(2, 3)
    for col in range(3):
        cx.issue('copy_if', linear.cols(col), zero, hinge)
    cx.release(zero)
    for side, lever in enumerate((reach, arm)):
        cross = emit_cross(cx, lever, axis)
        for col in range(3):
            cx.issue('copy_if', cross.cols(col), axis.cols(col), hinge)
        cx.issue('copy' if side else 'neg', torque.rows(side, 1), cross)
        cx.release(cross)
    return linear, torque


def _pair_dot(cx, left, right):
    terms = emit_dot3(cx, left, right)
    result = cx.binary('add', terms.rows(0, 1), terms.rows(1, 1))
    cx.release(terms)
    return result


def _project(cx, speed, response, target, force, dt, valid, active, impulse):
    zero = cx.binary('fill', speed, 0.)
    positive = cx.binary('greater', response, zero)
    solve = cx.select(valid, positive, 0.)
    cx.release(positive)
    disabled = cx.temp(1, 1, nl.int32)
    cx.issue('le', disabled, solve, 0.)
    product = cx.binary('mul', force, dt)
    budget = cx.select(valid, product, 0.)
    cx.release(product)
    previous = cx.select(solve, impulse, 0.)
    safe = cx.select(solve, response, 1.)
    error = cx.binary('sub', target, speed)
    change = emit_div(cx, error, safe)
    total = cx.select(solve, change, 0.)
    _release(cx, safe, error, change, solve)
    cx.issue('add', total, previous, total)
    for side in range(2):
        bound = cx.binary('copy' if side else 'neg', budget)
        cx.issue('copy_if', bound, zero, active.cols(side))
        clipped = cx.binary('greater', total, bound) if side else cx.binary('greater', bound, total)
        cx.issue('copy_if', total, bound, clipped)
        _release(cx, bound, clipped)
    delta = cx.binary('sub', total, previous)
    _release(cx, previous, zero)
    work = cx.binary('scale', response, .5)
    cx.issue('mul', work, work, delta)
    cx.issue('add', work, speed, work)
    cx.issue('mul', work, delta, work)
    return budget, total, delta, work, disabled


def _update(cx, state, increment):
    result = cx.binary('add', state, increment)
    magnitude = cx.binary('abs', increment)
    unchanged = cx.binary('le', magnitude, 0.)
    cx.issue('copy_if', result, state, unchanged)
    _release(cx, magnitude, unchanged, increment)
    return result


def emit(cx, xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
         limits, reference, target_speed, max_force, dt, valid, impulse):
    """Borrow all input tiles; return whole slots in Binding order."""
    twist = _twist(cx, xquat, local_axis, reference)
    axis = _math.emit_rotate(cx, local_axis, xquat.rows(0, 1))
    arm = _math.emit_rotate(cx, local_anchor, xquat)
    reach = cx.binary('sub', xpos.rows(1, 1), xpos.rows(0, 1))
    cx.issue('add', reach, reach, arm.rows(1, 1))
    separation = cx.binary('sub', reach, arm.rows(0, 1))
    slide = emit_dot3(cx, axis, separation)
    coordinate, active = _limits(cx, hinge, reference, twist, slide, limits, valid)
    _release(cx, twist, slide, separation)
    linear, torque = _jacobian(cx, axis, reach, arm.rows(1, 1), hinge)
    _release(cx, axis, reach, arm)
    spin = _math.emit_mat_vec(cx, inv_inertia, torque)
    relative = cx.binary('sub', velocity.rows(1, 1), velocity.rows(0, 1))
    speed = emit_dot3(cx, relative, linear)
    angular = _pair_dot(cx, omega, torque)
    cx.issue('add', speed, speed, angular)
    _release(cx, relative, angular)
    mass = cx.binary('add', inv_mass.rows(0, 1), inv_mass.rows(1, 1))
    response = emit_dot3(cx, linear, linear)
    cx.issue('mul', response, mass, response)
    rotational = _pair_dot(cx, torque, spin)
    cx.issue('add', response, response, rotational)
    _release(cx, mass, rotational, torque)
    budget, total, delta, work, disabled = _project(cx, speed, response, target_speed, max_force,
                                                   dt, valid, active, impulse)
    push = _scale(cx, delta, linear)
    cx.release(linear)
    move, turn = cx.temp(2, 3), cx.temp(2, 3)
    for side in range(2):
        for col in range(3):
            cx.issue('mul', move.rows(side, 1).cols(col), inv_mass.rows(side, 1), push.cols(col))
            cx.issue('mul', turn.rows(side, 1).cols(col), spin.rows(side, 1).cols(col), delta)
    cx.issue('neg', move.rows(0, 1), move.rows(0, 1))
    _release(cx, push, spin)
    updated = _update(cx, velocity, move)
    updated_spin = _update(cx, omega, turn)
    return coordinate, speed, active, response, budget, total, delta, work, updated, updated_spin, disabled


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    tails = ((2, 3), (2, 4), (2, 3), (2, 3), (2, 3), (2, 9), (2, 1), (1, 3), (1, 1), (1, 2)) + ((1, 1),) * 6
    flags = ('hinge', 'valid')
    inputs = [cx.temp(*tail, nl.int32 if name in flags else nl.float32)
              for name, tail in zip(BINDING.reads, tails, strict=True)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
               limits, reference, target_speed, max_force, dt, valid, impulse):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass,
                                        local_axis, hinge, limits, reference, target_speed, max_force, dt, valid,
                                        impulse)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    types = tuple(np.int32 if name in flags else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)
