"""Standalone maximal-coordinate rack projection on resident NKI tiles."""

from collections import namedtuple
from math import pi, tau
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives import prim_trig
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding

BINDING = Binding('maximal_rack_joint',
                  ('xpos', 'xquat', 'local_anchor', 'velocity', 'omega', 'inv_inertia', 'inv_mass', 'local_axis',
                   'pitch', 'sign', 'reference', 'backlash', 'beta', 'dt', 'valid', 'angle', 'impulse'),
                  ('coordinate', 'speed', 'position_error', 'velocity_error', 'active', 'bias', 'effective_mass',
                   'impulse', 'velocity', 'omega', 'residual', 'no_response', 'xpos', 'xquat'))
RackJointResult = namedtuple('RackJointResult', BINDING.writes)


class _Work:
    def __init__(self, cx):
        self.cx = cx
        self.scratch = []

    def own(self, tile):
        self.scratch.append(tile)
        return tile

    def op(self, name, left, right=None):
        return self.own(self.cx.binary(name, left, right))

    def choose(self, mask, yes, no):
        return self.own(self.cx.select(mask, yes, no))

    def dot(self, left, right):
        return self.own(_math.emit_dot3(self.cx, left, right))

    def rotate(self, vector, quat):
        return self.own(_math.emit_rotate(self.cx, vector, quat))

    def scale(self, scalar, vector):
        return self.own(_math._scale(self.cx, scalar, vector))

    def positive(self, value):
        return self.op('greater', value, self.op('fill', value, 0.))

    def inverse(self, value, mask):
        return self.own(emit_recip_or(self.cx, value, mask, 0., steps=0,
                                      seed=lambda ctx, safe: ctx.binary('recip_exact', safe)))

    def replace(self, original, updated, mask):
        result = self.op('copy', original)
        for col in range(original.shape[1]):
            self.cx.issue('copy_if', result.cols(col), updated.cols(col), mask)
        return result

    def bits(self, mask):
        result = self.cx.temp(*mask.shape, nl.int32)
        one = self.own(self.cx.temp(*mask.shape, nl.int32))
        self.cx.issue('fill', one, one, 1)
        self.cx.issue('fill', result, result, 0)
        self.cx.issue('copy_if', result, one, mask)
        return result

    def finish(self, *outputs):
        for tile in self.scratch:
            if tile not in outputs:
                self.cx.release(tile)
        return outputs


def _hinge(cx, base, tip, axis, angle):
    work = _Work(cx)
    op = work.op
    relative = work.own(_math.emit_quat_mul(cx, work.own(_math.emit_quat_inv(cx, base)), tip))
    real = relative.cols(0)
    axial = work.dot(relative.cols(1, 3), axis)
    norm = op('add', op('mul', real, real), op('mul', axial, axial))
    defined = work.positive(norm)
    signed = work.choose(op('lt', real, 0.), op('neg', axial), axial)
    magnitude = op('abs', real)
    half = work.own(prim_trig.emit_atan2(cx, signed, magnitude))
    principal = work.choose(work.positive(magnitude), op('scale', half, 2.), pi)
    turns = op('scale', op('sub', angle, principal), 1. / tau)
    count = op('abs', turns)
    rounded = op('offset', op('offset', count, 2.**23), -2.**23)
    absolute = work.choose(op('lt', count, 2.**23), rounded, count)
    whole = work.choose(op('lt', turns, 0.), op('neg', absolute), absolute)
    twist = work.choose(defined, op('add', principal, op('scale', whole, tau)), angle)
    total = op('add', work.rotate(axis, base), work.rotate(axis, tip))
    tangent = work.scale(work.inverse(op('scale', norm, 2.), defined), total)
    return work.finish(twist, tangent, defined)


def _project(cx, error, rate, response, defined, backlash, beta, dt, impulse):
    work = _Work(cx)
    op = work.op
    solve = op('mul', defined, work.positive(response))
    mass = work.inverse(response, solve)
    gain = op('mul', beta, work.inverse(dt, defined))
    delta = op('fill', rate, 0.)
    active, bias, accumulated = (cx.temp(1, 2) for _ in range(3))
    for side, direction in enumerate((1., -1.)):
        depth = op('sub', op('scale', error, -direction), backlash.cols(side))
        engaged = op('mul', defined, op('ge', depth, 0.))
        cx.issue('copy', active.cols(side), engaged)
        target = work.choose(engaged, op('mul', depth, gain), 0.)
        cx.issue('copy', bias.cols(side), target)
        enabled = op('mul', engaged, solve)
        old = work.choose(enabled, impulse.cols(side), 0.)
        inward = op('scale', op('add', rate, op('mul', response, delta)), direction)
        trial = op('add', old, op('mul', mass, op('sub', target, inward)))
        new = work.choose(op('mul', enabled, work.positive(trial)), trial, 0.)
        cx.issue('copy', accumulated.cols(side), new)
        delta = op('add', delta, op('scale', op('sub', new, old), direction))
    return work.finish(active, bias, mass, accumulated, delta, solve)


def _drift(cx, xpos, xquat, velocity, omega, inv_mass, inv_inertia, solve, dt):
    work = _Work(cx)
    op = work.op
    moving = work.positive(inv_mass)
    magnitude = op('mask_bits', inv_inertia, 0x7fffffff)
    one = op('fill', moving, 1.)
    for col in range(9):
        cx.issue('copy_if', moving, one, magnitude.cols(col))
    dynamic = op('mul_rows', moving, solve)
    step = op('mul_rows', dynamic, dt)
    position = work.own(_math.emit_scale_add(cx, xpos, step, velocity))
    axis, speed = emit_normalize3(cx, omega)
    rotation = work.own(_math.emit_axis_angle_to_quat(cx, work.own(axis), op('mul', step, work.own(speed))))
    product = work.own(_math.emit_quat_mul(cx, rotation, xquat))
    orientation = work.own(_math._normalize_quat(cx, product))
    return work.finish(work.replace(xpos, position, dynamic), work.replace(xquat, orientation, dynamic))


def emit(cx, body_id, xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis,
         pitch, sign, reference, backlash, beta, dt, valid, angle, impulse):
    """Borrow inputs, merge the two joint rows before applying inverse inertia."""
    (shaft, wheel), (guide, rack) = body_id
    work = _Work(cx)
    op = work.op
    twist, tangent, defined = _hinge(cx, xquat.rows(shaft, 1), xquat.rows(wheel, 1), local_axis.rows(0, 1), angle)
    work.scratch.extend((twist, tangent, defined))
    angular = work.dot(tangent, op('sub', omega.rows(wheel, 1), omega.rows(shaft, 1)))
    axis = work.rotate(local_axis.rows(1, 1), xquat.rows(guide, 1))
    base = work.rotate(local_anchor.rows(2, 1), xquat.rows(guide, 1))
    arm = work.rotate(local_anchor.rows(3, 1), xquat.rows(rack, 1))
    reach = op('add', op('sub', xpos.rows(rack, 1), xpos.rows(guide, 1)), arm)
    slide = work.dot(axis, op('sub', reach, base))
    start = work.own(_math.emit_cross(cx, reach, axis))
    end = work.own(_math.emit_cross(cx, arm, axis))
    linear = work.dot(axis, op('sub', velocity.rows(rack, 1), velocity.rows(guide, 1)))
    sliding = op('sub', op('add', linear, work.dot(end, omega.rows(rack, 1))), work.dot(start, omega.rows(guide, 1)))
    ratio = op('mul', sign, pitch)
    error = op('sub', op('sub', slide, op('mul', ratio, twist)), reference)
    rate = op('sub', sliding, op('mul', ratio, angular))

    force, torque = op('fill', velocity, 0.), op('fill', omega, 0.)
    for row, left, right in ((force, axis, axis), (torque, start, end)):
        cx.issue('neg', row.rows(guide, 1), left)
        cx.issue('copy', row.rows(rack, 1), right)
    hinge = work.scale(ratio, tangent)
    for body, operation in ((shaft, 'add'), (wheel, 'sub')):
        target = torque.rows(body, 1)
        cx.issue(operation, target, target, hinge)
    move = work.scale(inv_mass, force)
    spin = work.own(_math.emit_mat_vec(cx, inv_inertia, torque))

    def contract(trans, rot):
        terms = op('add', work.dot(force, trans), work.dot(torque, rot))
        total = terms.rows(0, 1)
        for body in range(1, terms.shape[0]):
            total = op('add', total, terms.rows(body, 1))
        return total

    response = contract(move, spin)
    active, bias, mass, accumulated, delta, solve = _project(
        cx, error, rate, response, work.choose(valid, defined, 0.), backlash, beta, dt, impulse)
    work.scratch.extend((active, delta, solve))

    amounts = op('mul_rows', op('fill', inv_mass, 1.), delta)
    changed = work.positive(op('abs', amounts))

    def correct(source, direction):
        change = work.scale(amounts, direction)
        mask = work.scale(changed, work.positive(op('abs', direction)))
        return work.choose(mask, op('add', source, change), source)

    updated = correct(velocity, move)
    rotated = correct(omega, spin)
    residual = op('add', op('sub', contract(updated, rotated), bias.cols(0)), bias.cols(1))
    position, orientation = _drift(cx, xpos, xquat, updated, rotated, inv_mass, inv_inertia, solve, dt)
    return work.finish(_math._join(cx, twist, slide), _math._join(cx, angular, sliding), error, rate,
                       work.bits(active), bias, mass, accumulated, updated, rotated, residual,
                       work.bits(op('le', solve, 0.)), position, orientation)


def build(m=None, G=1, *, nbody=4, body_id=((0, 1), (2, 3))):
    pairs = np.asarray(body_id)
    if pairs.shape != (2, 2) or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError('expected two pairs of integer body indices')
    if ((pairs < 0) | (pairs >= nbody)).any() or (pairs[:, 0] == pairs[:, 1]).any():
        raise ValueError('expected distinct in-range bodies per joint')
    pairs = tuple(tuple(map(int, pair)) for pair in pairs)
    if m is not None:
        return m.cache((__name__, G, nbody, pairs), lambda: build(G=G, nbody=nbody, body_id=pairs))
    cx = _conv.Context(G)
    layout = ((nbody, 3), (nbody, 4), (4, 3), (nbody, 3), (nbody, 3), (nbody, 9), (nbody, 1), (2, 3),
              (1, 1), (1, 1), (1, 1), (1, 2), (1, 1), (1, 1), (1, 1), (1, 1), (1, 2))
    inputs = [cx.temp(*shape, nl.int32 if name == 'valid' else nl.float32)
              for name, shape in zip(BINDING.reads, layout, strict=True)]
    outputs = tuple(tile.slot for tile in emit(cx, pairs, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis,
               pitch, sign, reference, backlash, beta, dt, valid, angle, impulse):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis,
                                        pitch, sign, reference, backlash, beta, dt, valid, angle, impulse)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    types = tuple(np.int32 if name == 'valid' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, body_id, local_axis,
        pitch, sign, reference, backlash, beta, dt, valid, angle=0, impulse=0, *, G=1):
    """Broadcast rack joint inputs and launch the physical batches in the NKI simulator."""
    nenv, nbody, _ = xpos.shape
    if any(field.dtype != np.float32 for field in (xpos, xquat, velocity, omega, inv_inertia, inv_mass)):
        raise ValueError('expected float32 body arrays')
    valid = np.broadcast_to(valid, (nenv,))
    if valid.dtype != np.bool_:
        raise ValueError('expected boolean valid')
    pitch, sign, reference, beta, dt, angle = (np.broadcast_to(np.asarray(value, np.float32), (nenv,))
                                               for value in (pitch, sign, reference, beta, dt, angle))
    backlash, impulse = (np.broadcast_to(np.asarray(value, np.float32), (nenv, 2)) for value in (backlash, impulse))
    if (valid & ((dt <= 0) | (pitch <= 0) | (abs(sign) != 1) | (backlash < 0).any(axis=1))).any():
        raise ValueError('expected positive dt and pitch, unit sign and nonnegative backlash')
    local_axis = np.broadcast_to(local_axis, (nenv, 2, 3))
    local_anchor = np.broadcast_to(local_anchor, (nenv, 2, 2, 3))
    kernel = build(G=G, nbody=nbody, body_id=body_id)
    fields = (xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis,
              pitch, sign, reference, backlash, beta, dt, valid, angle, impulse)
    data = SimpleNamespace(nenv=nenv, **dict(zip(BINDING.reads, fields, strict=True)))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    tails = ((2,), (2,), (), (), (2,), (2,), (), (2,), (nbody, 3), (nbody, 3), (), (), (nbody, 3), (nbody, 4))
    result = []
    for index, tail in enumerate(tails):
        dtype = bool if BINDING.writes[index] in ('active', 'no_response') else np.float32
        array = np.concatenate([batch[index] for batch in batches]) if batches else np.empty(0, dtype)
        result.append(array.reshape(-1, *tail)[:nenv].astype(dtype, copy=False))
    return RackJointResult(*result)
