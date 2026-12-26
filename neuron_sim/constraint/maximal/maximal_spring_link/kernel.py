"""Resident spring loads and maximal-coordinate free motion, static incidence only."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3, emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('maximal_spring_link', (
    'xpos', 'xquat', 'velocity', 'omega', 'mass', 'inertia', 'local_anchor', 'rest_length',
    'stiffness', 'damping', 'dt', 'tension_only', 'valid', 'fixed'), (
    'anchors', 'point_velocity', 'length', 'speed', 'tension', 'endpoint_force', 'endpoint_torque',
    'force', 'torque', 'velocity', 'omega', 'xpos', 'xquat', 'active', 'dynamic', 'failed'))
SpringLinkResult = namedtuple('SpringLinkResult', BINDING.writes)


def _difference(cx, pairs):
    result = cx.temp(pairs.shape[0] // 2, 3)
    for link in range(result.shape[0]):
        cx.issue('sub', result.rows(link, 1), pairs.rows(2 * link + 1, 1), pairs.rows(2 * link, 1))
    return result


def _loads(cx, ids):
    fields = cx.fields
    indices = tuple(max(body, 0) for body in ids)
    pos, quat, vel, spin = (_conv.gather_static(cx, fields[name], indices)
                            for name in ('xpos', 'xquat', 'velocity', 'omega'))
    arm = _math.emit_rotate(cx, fields['local_anchor'], quat)
    anchors = cx.binary('add', pos, arm)
    points = _math.emit_cross(cx, spin, arm)
    cx.issue('add', points, points, vel)
    _math._release(cx, pos, quat, vel, spin)
    for index, body in enumerate(ids):
        if body == -1:
            cx.issue('copy', anchors.rows(index, 1), fields['local_anchor'].rows(index, 1))
            for tile in (points, arm):
                row = tile.rows(index, 1)
                cx.issue('fill', row, row, 0.)

    delta = _difference(cx, anchors)
    relative = _difference(cx, points)
    square = _math.emit_dot3(cx, delta, delta)
    zero = cx.binary('le', square, 0.)
    positive = cx.binary('le', zero, 0.)
    safe = cx.select(positive, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', inverse, inverse, positive)
    length = cx.binary('mul', square, inverse)
    axis = _math._scale(cx, inverse, delta)
    speed = _math.emit_dot3(cx, axis, relative)
    _math._release(cx, delta, relative, square, safe, inverse, positive)
    stretch = cx.binary('sub', length, fields['rest_length'])
    raw = cx.binary('mul', fields['stiffness'], stretch)
    drag = cx.binary('mul', fields['damping'], speed)
    cx.issue('add', raw, raw, drag)
    slack = cx.binary('lt', stretch, 0.)
    pushing = cx.binary('le', raw, 0.)
    release = cx.binary('add', slack, pushing)
    cx.issue('mul', release, release, fields['tension_only'])
    cx.issue('add', release, release, zero)
    enabled = cx.binary('le', release, 0.)
    active = cx.binary('mul', enabled, fields['valid'])
    tension = cx.select(active, raw, 0.)
    pull = _math._scale(cx, tension, axis)
    _math._release(cx, zero, stretch, raw, drag, slack, pushing, release, enabled, axis)
    pair = cx.temp(len(ids), 3)
    for link in range(len(ids) // 2):
        cx.issue('copy', pair.rows(2 * link, 1), pull.rows(link, 1))
        cx.issue('neg', pair.rows(2 * link + 1, 1), pull.rows(link, 1))
    moment = _math.emit_cross(cx, arm, pair)
    _math._release(cx, pull, arm)
    force, torque = (cx.temp(*fields['xpos'].shape) for _ in range(2))
    for total, part in ((force, pair), (torque, moment)):
        cx.issue('fill', total, total, 0.)
        for index, body in enumerate(ids):
            if body >= 0:
                row = total.rows(body, 1)
                cx.issue('add', row, row, part.rows(index, 1))
    return anchors, points, length, speed, tension, pair, moment, force, torque, active


def _solve(cx, world, net, dynamic):
    count = world.shape[0]
    alpha, failed = cx.temp(count, 3), cx.temp(count, 1)
    matrix, rhs = cx.temp(3, 3), cx.temp(3, 1)
    for body in range(count):
        mask = dynamic.rows(body, 1)
        for row in range(3):
            cx.issue('copy', rhs.rows(row, 1), net.rows(body, 1).cols(row))
            for col in range(3):
                entry = matrix.rows(row, 1).cols(col)
                cx.issue('fill', entry, entry, float(row == col))
                cx.issue('copy_if', entry, world.rows(body, 1).cols(3 * row + col), mask)
        inverse, bad = _chol.emit_factor(cx, matrix)
        _chol.emit_solve(cx, matrix, inverse, rhs)
        cx.issue('copy', failed.rows(body, 1), bad)
        for row in range(3):
            cx.issue('copy', alpha.rows(body, 1).cols(row), rhs.rows(row, 1))
        _math._release(cx, inverse, bad)
    _math._release(cx, matrix, rhs)
    return alpha, failed


def emit(cx, ids):
    """Emit one step; ids is the flattened, link-major endpoint table."""
    fields = cx.fields
    *links, force, torque, active = _loads(cx, ids)
    static = cx.binary('le', fields['mass'], 0.)
    cx.issue('add', static, static, fields['fixed'])
    dynamic = cx.binary('le', static, 0.)
    cx.release(static)
    inv_mass = emit_recip_or(cx, fields['mass'], dynamic, 0.)
    accel = _math._scale(cx, inv_mass, force)
    velocity = _math.emit_scale_add(cx, fields['velocity'], fields['dt'], accel)
    position = _math.emit_scale_add(cx, fields['xpos'], fields['dt'], velocity)
    _math._release(cx, inv_mass, accel)
    rotation = _math.emit_quat_to_mat(cx, fields['xquat'])
    rotated = _math.emit_mat_mat(cx, rotation, fields['inertia'])
    transpose = _math.emit_mat_t(cx, rotation)
    world = _math.emit_mat_mat(cx, rotated, transpose)
    _math._release(cx, rotation, rotated, transpose)
    momentum = _math.emit_mat_vec(cx, world, fields['omega'])
    gyro = _math.emit_cross(cx, fields['omega'], momentum)
    net = cx.binary('sub', torque, gyro)
    _math._release(cx, momentum, gyro)
    alpha, failed = _solve(cx, world, net, dynamic)
    omega = _math.emit_scale_add(cx, fields['omega'], fields['dt'], alpha)
    _math._release(cx, world, net, alpha)
    axis, speed = emit_normalize3(cx, omega)
    angle = cx.binary('mul', fields['dt'], speed)
    delta = _math.emit_axis_angle_to_quat(cx, axis, angle)
    updated = _math.emit_quat_mul(cx, delta, fields['xquat'])
    orientation = _math._normalize_quat(cx, updated)
    _math._release(cx, axis, speed, angle, delta, updated)
    hold = cx.binary('le', dynamic, 0.)
    state = velocity, omega, position, orientation
    for result, name in zip(state, ('velocity', 'omega', 'xpos', 'xquat'), strict=True):
        for col in range(result.shape[1]):
            cx.issue('copy_if', result.cols(col), fields[name].cols(col), hold)
    cx.release(hold)
    return (*links, force, torque, *state, active, dynamic, failed)


def build(m=None, G=1, *, nbody=None, body_id=None):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nbody=m.nbody, body_id=m.body_id))
    table = np.asarray(body_id)
    if table.ndim != 2 or table.shape[1] != 2 or not len(table) or not np.issubdtype(table.dtype, np.integer):
        raise ValueError('expected a nonempty table of integer pairs')
    ids = tuple(map(int, table.ravel()))
    if any(body < -1 or body >= nbody for body in ids) or any(left == right for left, right in table):
        raise ValueError('expected distinct bodies or a body and world')
    cx = _conv.Context(G)
    link = (len(table), 1)
    vector = (nbody, 3)
    scalar = (nbody, 1)
    inputs = (vector, (nbody, 4), vector, vector, scalar, (nbody, 9), (len(ids), 3),
              link, link, link, scalar, link, link, scalar)
    cx.fields = {name: cx.temp(*shape) for name, shape in zip(BINDING.reads, inputs, strict=True)}
    outputs = tuple(tile.slot for tile in emit(cx, ids))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)
    dtypes = (np.float32,) * 11 + (np.int32,) * 3

    @nki.jit
    def kernel(xpos, xquat, velocity, omega, mass, inertia, local_anchor, rest_length,
               stiffness, damping, dt, tension_only, valid, fixed):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, value in enumerate((xpos, xquat, velocity, omega, mass, inertia, local_anchor,
                                       rest_length, stiffness, damping, dt, tension_only, valid, fixed)):
            nisa.dma_copy(dst=slots[index], src=value)
        _chol.execute_ops(slots, ops)
        results = []
        for index, slot in enumerate(outputs):
            dtype = nl.int32 if index >= 13 else nl.float32
            result = nl.ndarray(shapes[slot], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(inputs)], dtypes)


def prepare(xpos, xquat, velocity, omega, mass, inertia, body_id, local_anchor, rest_length,
            stiffness, damping, dt, tension_only=False, valid=True, fixed=False):
    """Broadcast standalone tensor ports without deriving any state-dependent quantities."""
    nenv, nbody, width = xpos.shape
    bodies = (nenv, nbody)
    links = (nenv, len(body_id))
    if width != 3 or velocity.shape != xpos.shape or omega.shape != xpos.shape or xquat.shape != bodies + (4,):
        raise ValueError('invalid body state shapes')
    if any(value.dtype != np.float32 for value in (xpos, xquat, velocity, omega, mass, inertia)):
        raise TypeError('expected float32 body state')
    if any(np.asarray(mask).dtype != np.bool_ for mask in (tension_only, valid, fixed)):
        raise ValueError('expected boolean masks')
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))[:, None]
    values = (xpos, xquat, velocity, omega, mass, inertia, local_anchor, rest_length,
              stiffness, damping, step, tension_only, valid, fixed)
    shapes = (xpos.shape, xquat.shape, xpos.shape, xpos.shape, bodies, bodies + (3, 3),
              links + (2, 3), links, links, links, bodies, links, links, bodies)
    fields = {name: np.broadcast_to(value, shape)
              for name, value, shape in zip(BINDING.reads, values, shapes, strict=True)}
    if not (step > 0).all() or any(not (fields[name] >= 0).all()
                                    for name in ('mass', 'rest_length', 'stiffness', 'damping')):
        raise ValueError('expected positive dt and nonnegative mass and link parameters')
    return SimpleNamespace(nenv=nenv, body_id=body_id, **fields)


def collect(data, batches):
    ends = data.local_anchor.shape
    links, bodies = data.valid.shape, data.fixed.shape
    vector = data.xpos.shape
    shapes = (ends, ends, links, links, links, ends, ends, vector, vector, vector, vector,
              vector, data.xquat.shape, links, bodies, bodies)
    chunks = [[] for _ in shapes]
    for outputs in batches:
        for parts, value, shape in zip(chunks, outputs, shapes, strict=True):
            parts.append(value.reshape(-1, *shape[1:]))
    return SpringLinkResult(*(np.concatenate(parts)[:data.nenv] if parts else
                              np.empty(shape, np.int32 if index >= 13 else np.float32)
                              for index, (parts, shape) in enumerate(zip(chunks, shapes, strict=True))))


def run(*args, **kwargs):
    data = prepare(*args, **kwargs)
    kernel = build(nbody=data.xpos.shape[1], body_id=data.body_id)
    result = collect(data, (kernel.simulate_batch(*batch) for batch in kernel.batches(data)))
    if result.failed.any():
        raise ValueError('expected positive definite dynamic inertia')
    return result
