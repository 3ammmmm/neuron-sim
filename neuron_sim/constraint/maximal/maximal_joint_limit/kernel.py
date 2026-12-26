"""One maximal-coordinate hinge or slide limit per environment."""

from collections import namedtuple
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_trig import emit_atan2, emit_sincos
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_joint_limit',
                  ('xpos', 'xquat', 'local_anchor', 'velocity', 'omega', 'inv_inertia', 'inv_mass',
                   'local_axis', 'hinge', 'limits', 'reference', 'beta', 'dt', 'valid', 'impulse'),
                  ('coordinate', 'speed', 'active', 'bias', 'effective_mass', 'impulse', 'velocity', 'omega',
                   'no_response'))
_SHAPES = ((2, 3), (2, 4), (2, 3), (2, 3), (2, 3), (2, 9), (2, 1), (1, 3), (1, 1), (1, 2),
           (1, 1), (1, 1), (1, 1), (1, 1), (1, 2))


JointLimitResult = namedtuple('JointLimitResult', BINDING.writes)


def _twist(cx, quat, axis, reference):
    op = cx.binary
    left, right = _math.emit_quat_inv(cx, quat.rows(0, 1)), quat.rows(1, 1)
    first, second = left.cols(1, 3), right.cols(1, 3)
    scalar = op('sub', op('mul', left.cols(0), right.cols(0)), _math.emit_dot3(cx, first, second))
    weighted = op('add', _math._scale(cx, left.cols(0), second), _math._scale(cx, right.cols(0), first))
    axial = _math.emit_dot3(cx, op('add', weighted, _math.emit_cross(cx, first, second)), axis)
    sine, cosine = emit_sincos(cx, op('scale', reference, 0.5))
    real = op('add', op('mul', scalar, cosine), op('mul', axial, sine))
    imag = op('sub', op('mul', axial, cosine), op('mul', scalar, sine))
    signed = cx.select(op('lt', real, 0.), op('neg', imag), imag)
    magnitude = op('abs', real)
    angle = op('scale', emit_atan2(cx, signed, magnitude), 2.)
    return cx.select(op('le', magnitude, 0.), op('fill', angle, pi), angle)


def _project(cx, displacement, bounds, speed, response, beta, dt, valid, impulse):
    op = cx.binary
    disabled = cx.select(valid, op('le', response, 0.), 1.)
    no_response = cx.temp(1, 1, nl.int32)
    cx.issue('copy', no_response, disabled)
    movable = op('le', disabled, 0.)
    inverse = emit_recip_or(cx, response, movable, 0.)
    gain = op('mul', beta, emit_recip_or(cx, dt, valid, 0.))
    active = cx.temp(1, 2, nl.int32)
    bias, mass, total = (cx.temp(1, 2) for _ in range(3))
    delta = op('fill', speed, 0.)
    for row, direction in enumerate((1., -1.)):
        gap = op('scale', op('sub', displacement, bounds.cols(row)), direction)
        hit = cx.select(valid, op('le', gap, 0.), 0.)
        cx.issue('copy', active.cols(row), hit)
        cx.issue('mul', bias.cols(row), cx.select(hit, op('neg', gap), 0.), gain)
        solve = op('mul', hit, movable)
        cx.issue('copy', mass.cols(row), cx.select(solve, inverse, 0.))
        old = cx.select(solve, impulse.cols(row), 0.)
        inward = op('scale', op('add', speed, op('mul', response, delta)), direction)
        trial = op('add', old, op('mul', mass.cols(row), op('sub', bias.cols(row), inward)))
        cx.issue('copy', total.cols(row), cx.select(op('lt', trial, 0.), op('fill', trial, 0.), trial))
        delta = op('add', delta, op('scale', op('sub', total.cols(row), old), direction))
    return active, bias, mass, total, delta, no_response


def emit(cx, xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
         limits, reference, beta, dt, valid, impulse):
    """Borrow all input tiles; return owned result tiles in binding order."""
    borrowed = set(range(len(cx.shapes))) - cx.free
    op = cx.binary
    dot = _math.emit_dot3
    axis = _math.emit_rotate(cx, local_axis, xquat.rows(0, 1))
    arm = _math.emit_rotate(cx, local_anchor, xquat)

    def difference(pair):
        return op('sub', pair.rows(1, 1), pair.rows(0, 1))

    separation = op('add', difference(xpos), difference(arm))
    origin = cx.select(hinge, reference, 0.)
    displacement = cx.select(hinge, _twist(cx, xquat, local_axis, reference), dot(cx, axis, separation))
    coordinate = op('add', origin, displacement)
    bounds = op('sub', limits, _math._join(cx, origin, origin))
    mask = _math._join(cx, hinge, hinge, hinge)
    linear = cx.select(mask, op('fill', axis, 0.), axis)
    angular = cx.temp(2, 3)
    for body, lever in enumerate((op('add', arm.rows(0, 1), separation), arm.rows(1, 1))):
        direction = cx.select(mask, axis, _math.emit_cross(cx, lever, axis))
        cx.issue('neg' if body == 0 else 'copy', angular.rows(body, 1), direction)
    spin = _math.emit_mat_vec(cx, inv_inertia, angular)

    def pair_sum(pair):
        return op('add', pair.rows(0, 1), pair.rows(1, 1))

    speed = op('add', dot(cx, difference(velocity), linear), pair_sum(dot(cx, omega, angular)))
    response = op('add', op('mul', pair_sum(inv_mass), dot(cx, linear, linear)), pair_sum(dot(cx, angular, spin)))
    active, bias, mass, total, delta, disabled = _project(cx, displacement, bounds, speed, response,
                                                         beta, dt, valid, impulse)
    push = _math._scale(cx, delta, linear)
    updated = cx.temp(2, 3)
    rotation = cx.temp(2, 3)
    for body in (0, 1):
        change = _math._scale(cx, inv_mass.rows(body, 1), push if body else op('neg', push))
        cx.issue('add', updated.rows(body, 1), velocity.rows(body, 1), change)
        cx.issue('add', rotation.rows(body, 1), omega.rows(body, 1), _math._scale(cx, delta, spin.rows(body, 1)))
    outputs = coordinate, speed, active, bias, mass, total, updated, rotation, disabled
    for slot in set(range(len(cx.shapes))) - cx.free - borrowed - {tile.slot for tile in outputs}:
        cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))
    return outputs


def build(m=None, G=1):
    cx = _conv.Context(G)
    types = tuple(np.int32 if name in ('hinge', 'valid') else np.float32 for name in BINDING.reads)
    inputs = [cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
              for shape, dtype in zip(_SHAPES, types, strict=True)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
               limits, reference, beta, dt, valid, impulse):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
                   limits, reference, beta, dt, valid, impulse)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
        limits, reference, beta, dt, valid, impulse=0):
    """Pack standalone float32 ports, simulate physical batches and trim padding."""
    count = len(xpos)
    bodies = (xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass)
    if any(array.dtype != np.float32 for array in bodies):
        raise ValueError('expected float32 body arrays')
    if any(np.asarray(flag).dtype != np.bool_ for flag in (hinge, valid)):
        raise ValueError('expected boolean hinge and valid')
    data = SimpleNamespace(nenv=count, **dict(zip(BINDING.reads[:7], bodies, strict=True)))
    ports = (local_axis, hinge, limits, reference, beta, dt, valid, impulse)
    for name, value, shape in zip(BINDING.reads[7:], ports, _SHAPES[7:], strict=True):
        dtype = bool if name in ('hinge', 'valid') else np.float32
        tail = () if shape[1] == 1 else (shape[1],)
        setattr(data, name, np.broadcast_to(np.asarray(value, dtype=dtype), (count, *tail)))
    if any(enabled and (step <= 0 or lower > upper)
           for enabled, step, (lower, upper) in zip(data.valid, data.dt, data.limits, strict=True)):
        raise ValueError('expected positive dt and ordered limits')
    kernel = build()
    outputs = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    result = []
    for index, shape in enumerate(((), (), (2,), (2,), (2,), (2,), (2, 3), (2, 3), ())):
        dtype = bool if kernel.writes[index] in ('active', 'no_response') else np.float32
        array = np.empty((count, *shape), dtype=dtype)
        for batch, fields in enumerate(outputs):
            target = array[128 * batch:128 * (batch + 1)]
            target[:] = fields[index].reshape(128, *shape)[:len(target)]
        result.append(array)
    return JointLimitResult(*result)
