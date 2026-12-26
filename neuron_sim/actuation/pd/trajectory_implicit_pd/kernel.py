"""Runtime Hermite trajectories and coupled implicit feedback on resident tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'trajectory_implicit_pd',
    ('inertia', 'qpos', 'qvel', 'time', 'key_time', 'key_qpos', 'key_qvel', 'kp', 'kd',
     'timestep', 'force_min', 'force_max', 'enabled', 'qfrc_applied'),
    ('target_qpos', 'target_qvel', 'target_qacc', 'unlimited_force', 'actuator_force', 'qacc', 'interval'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _expand(cx, scalar, width):
    result = cx.temp(1, width)
    for axis in range(width):
        cx.issue('copy', result.cols(axis), scalar)
    return result


def _locate(cx):
    fields = cx.fields
    keys, clock, index = fields['key_time'], fields['time'], fields['interval']
    count = keys.shape[0]
    width = fields['key_qpos'].shape[1]
    tables = (keys, fields['key_qpos'], fields['key_qvel'])
    endpoints = [cx.binary('copy', table.rows(row, 1)) for table in tables for row in (count - 2, count - 1)]
    cx.issue('fill', index, index, float(count - 1))
    candidate = cx.temp(1, 1)
    for row in reversed(range(count)):
        before = cx.binary('greater', keys.rows(row, 1), clock)
        cx.issue('fill', candidate, candidate, float(row - 1))
        cx.issue('copy_if', index, candidate, before)
        if 0 < row < count - 1:
            mask = _expand(cx, before, width)
            for number, table in enumerate(tables):
                for side in range(2):
                    cx.issue('copy_if', endpoints[2 * number + side], table.rows(row - 1 + side, 1),
                             mask if number else before)
            cx.release(mask)
        cx.release(before)
    cx.release(candidate)
    return endpoints


def _sample(cx):
    fields = cx.fields
    pos, vel, acc, index = (fields[name] for name in ('target_qpos', 'target_qvel', 'target_qacc', 'interval'))
    width = pos.shape[1]
    start, end, left, right, initial, final = _locate(cx)
    duration = cx.binary('sub', end, start)
    elapsed = cx.binary('sub', fields['time'], start)
    cx.release(start)
    cx.release(end)
    delta = _expand(cx, elapsed, width)
    cx.release(elapsed)
    inverse = emit_recip(cx, duration)
    inv = _expand(cx, inverse, width)
    cx.release(inverse)
    cx.issue('mul', duration, duration, duration)
    inverse = emit_recip(cx, duration)
    inv_square = _expand(cx, inverse, width)
    cx.release(inverse)
    cx.release(duration)

    slope = cx.binary('sub', right, left)
    cx.issue('mul', slope, slope, inv)
    quadratic = cx.binary('scale', slope, 3.)
    cx.issue('scale', vel, initial, 2.)
    cx.issue('sub', quadratic, quadratic, vel)
    cx.issue('sub', quadratic, quadratic, final)
    cx.issue('mul', quadratic, quadratic, inv)
    cx.release(inv)
    cubic = cx.binary('add', initial, final)
    cx.release(final)
    cx.issue('scale', slope, slope, 2.)
    cx.issue('sub', cubic, cubic, slope)
    cx.release(slope)
    cx.issue('mul', cubic, cubic, inv_square)
    cx.release(inv_square)
    cx.issue('mul', pos, delta, cubic)
    cx.issue('add', pos, quadratic, pos)
    cx.issue('mul', pos, delta, pos)
    cx.issue('add', pos, initial, pos)
    cx.issue('mul', pos, delta, pos)
    cx.issue('add', pos, left, pos)
    cx.issue('scale', quadratic, quadratic, 2.)
    for output, factor in ((vel, 3.), (acc, 6.)):
        cx.issue('scale', output, delta, factor)
        cx.issue('mul', output, output, cubic)
        cx.issue('add', output, quadratic, output)
    cx.issue('mul', vel, delta, vel)
    cx.issue('add', vel, initial, vel)
    for tile in (initial, delta, cubic, quadratic):
        cx.release(tile)
    zero = cx.binary('fill', pos, 0.)
    last = fields['key_time'].shape[0] - 1
    for op, threshold, endpoint in (('lt', 0., left), ('ge', float(last), right)):
        hold = cx.binary(op, index, threshold)
        mask = _expand(cx, hold, width)
        cx.release(hold)
        for output, value in ((pos, endpoint), (vel, zero), (acc, zero)):
            cx.issue('copy_if', output, value, mask)
        cx.release(mask)
        cx.release(endpoint)
    cx.release(zero)


def _solve(cx, matrix, vector):
    size = matrix.shape[0]
    rhs = cx.temp(size, 1)
    for axis in range(size):
        cx.issue('copy', rhs.rows(axis, 1), vector.cols(axis))
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    for axis in range(size):
        cx.issue('copy', vector.cols(axis), rhs.rows(axis, 1))
    for tile in (inverse, failed, rhs):
        cx.release(tile)


def emit(cx, model, constants):
    _sample(cx)
    fields = cx.fields
    mass, pos, vel, kp, kd, load, enabled = (fields[name] for name in
                                           ('inertia', 'qpos', 'qvel', 'kp', 'kd', 'qfrc_applied', 'enabled'))
    goal, speed, target, raw, force, acc, _ = (fields[name] for name in BINDING.writes)
    size = mass.shape[0]
    dt = _expand(cx, fields['timestep'], size)
    work = cx.binary('mul_rows', mass, target)
    product = cx.temp(size, 1)
    cx.issue('sum_cols', product, work)
    for axis in range(size):
        cx.issue('copy', raw.cols(axis), product.rows(axis, 1))
    cx.release(product)
    cx.issue('sub', force, goal, pos)
    cx.issue('mul', acc, dt, vel)
    cx.issue('sub', force, force, acc)
    cx.issue('mul', force, kp, force)
    cx.issue('sub', acc, speed, vel)
    cx.issue('mul', acc, kd, acc)
    cx.issue('add', force, force, acc)
    cx.issue('add', raw, raw, force)
    disabled = cx.binary('lt', enabled, 0.5)
    zero = cx.binary('fill', raw, 0.)
    cx.issue('copy_if', raw, zero, disabled)
    drag = cx.binary('mul', dt, kp)
    cx.issue('add', drag, kd, drag)
    cx.issue('mul', drag, dt, drag)
    cx.release(dt)
    cx.issue('copy_if', drag, zero, disabled)
    cx.issue('copy', work, mass)
    for axis in range(size):
        diagonal = work.rows(axis, 1).cols(axis)
        cx.issue('add', diagonal, diagonal, drag.cols(axis))
    cx.issue('add', acc, raw, load)
    _solve(cx, work, acc)
    cx.issue('mul', acc, drag, acc)
    cx.release(drag)
    cx.issue('sub', raw, raw, acc)
    cx.issue('copy', force, raw)
    for bound, lower in ((fields['force_min'], True), (fields['force_max'], False)):
        outside = cx.binary('greater', bound, force) if lower else cx.binary('greater', force, bound)
        cx.issue('copy_if', force, bound, outside)
        cx.release(outside)
    cx.issue('copy_if', force, zero, disabled)
    cx.release(disabled)
    cx.release(zero)
    cx.issue('add', acc, force, load)
    cx.issue('copy', work, mass)
    _solve(cx, work, acc)
    cx.release(work)


def build(m=None, G=1, *, nv=None, nkey=None):
    """Specialize only the axis and knot counts; interval is searchsorted(right) minus one."""
    if m is not None:
        size = m.nv if nv is None else nv
        count = getattr(m, 'nkey', None) if nkey is None else nkey
        return m.cache((__name__, G, size, count), lambda: build(G=G, nv=size, nkey=count))
    if type(nv) is not int or nv < 1 or type(nkey) is not int or nkey < 2:
        raise ValueError('Expected positive nv and at least two keys')
    cx = _conv.Context(G)
    dimensions = dict(inertia=(nv, nv), key_time=(nkey, 1), key_qpos=(nkey, nv), key_qvel=(nkey, nv),
                      time=(1, 1), timestep=(1, 1), interval=(1, 1))
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(*dimensions.get(name, (1, nv)))
    emit(cx, m, ())
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qpos, qvel, time, key_time, key_qpos, key_qvel, kp, kd, timestep,
               force_min, force_max, enabled, qfrc_applied):
        inputs = (inertia, qpos, qvel, time, key_time, key_qpos, key_qvel, kp, kd, timestep,
                  force_min, force_max, enabled, qfrc_applied)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dtype = nl.int32 if index == outputs[-1] else nl.float32
            out = nl.ndarray(shapes[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name == 'enabled' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def bind(inertia, qpos, qvel, time, key_time, key_qpos, key_qvel, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_applied=0):
    mass = np.asarray(inertia, np.float32)
    if mass.ndim != 3 or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError('Expected a symmetric inertia batch')
    nenv, size = mass.shape[:2]
    keys, positions, velocities = (np.asarray(value, np.float32) for value in (key_time, key_qpos, key_qvel))
    if keys.ndim != 1 or keys.size < 2 or not np.isfinite(keys).all() or (keys[1:] <= keys[:-1]).any():
        raise ValueError('Expected at least two strictly increasing finite key times')
    if positions.shape != (keys.size, size) or velocities.shape != positions.shape:
        raise ValueError('Expected key positions and velocities of shape (nkey, nv)')

    def clock(value):
        array = np.asarray(value, np.float32)
        return np.broadcast_to(array[:, None] if array.ndim == 1 else array, (nenv, 1))[:, 0]

    def vector(value):
        return np.broadcast_to(np.asarray(value, np.float32), (nenv, size))

    tables = [np.broadcast_to(table, (nenv, *table.shape)) for table in (keys, positions, velocities)]
    inputs = (mass, vector(qpos), vector(qvel), clock(time), *tables, vector(kp), vector(kd), clock(timestep),
              vector(force_min), vector(force_max), np.broadcast_to(np.asarray(enabled, bool), (nenv, size)),
              vector(qfrc_applied))
    outputs = [np.empty((nenv, size), np.float32) for name in BINDING.writes[:-1]]
    data = _Data(nenv, np.float32, *inputs, *outputs, np.empty(nenv, np.int32))
    if ((data.timestep <= 0).any() or (data.kp < 0).any() or (data.kd < 0).any()
            or (data.force_min > data.force_max).any()):
        raise ValueError('Expected positive timesteps, nonnegative gains and ordered force limits')
    return data


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.inertia.shape[1], nkey=data.key_time.shape[1]).simulate(data)
    return tuple(getattr(result, name) for name in BINDING.writes[:-1])
