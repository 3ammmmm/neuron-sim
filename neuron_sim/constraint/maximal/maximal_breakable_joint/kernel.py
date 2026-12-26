"""One maximal-coordinate step with ordered block sweeps and persistent failure clocks."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding


class BreakState(NamedTuple):
    step: int
    time: np.ndarray
    warm: np.ndarray
    duration: np.ndarray
    first_step: np.ndarray
    first_time: np.ndarray
    first_load: np.ndarray
    cause: np.ndarray

    @property
    def broken(self):
        return self.first_step >= 0


class BreakableResult(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    active: np.ndarray
    impulse: np.ndarray
    load: np.ndarray
    over: np.ndarray
    just_broken: np.ndarray
    state: BreakState


BINDING = Binding('maximal_breakable_joint', (
    'xpos', 'xquat', 'velocity', 'omega', 'mass', 'inertia', 'force', 'torque', 'gravity', 'dt',
    'fixed', 'kinematic', 'local_pos', 'local_quat', 'ref_pos', 'ref_quat', 'limits', 'hold', 'beta', 'valid',
    *BreakState._fields), (*BreakableResult._fields[:-1], *BreakState._fields))

_MASKS = ('fixed', 'kinematic', 'valid', 'cause', 'active', 'over', 'just_broken')
_INTEGER = (*_MASKS, 'step', 'first_step')


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _choose(cx, mask, yes, no=0.):
    result = cx.temp(*yes.shape)
    for col in range(yes.shape[1]):
        dst = result.cols(col)
        if isinstance(no, _conv.Tile):
            cx.issue('copy', dst, no.cols(col))
        else:
            cx.issue('fill', dst, dst, no)
        cx.issue('copy_if', dst, yes.cols(col), mask)
    return result


def _predict(cx, step):
    fields = cx.fields
    op = cx.binary
    dynamic = op('mul', op('greater', fields['mass'], op('fill', fields['mass'], 0.)),
                 op('le', op('add', fields['fixed'], fields['kinematic']), 0.))
    inv_mass = emit_recip_or(cx, fields['mass'], dynamic, 0., seed=_vector_recip, steps=0)
    rotation = _math.emit_quat_to_mat(cx, fields['xquat'])
    world = _math.emit_mat_mat(cx, _math.emit_mat_mat(cx, rotation, fields['inertia']),
                               _math.emit_mat_t(cx, rotation))
    inverse = cx.temp(*world.shape)
    for body in range(world.shape[0]):
        matrix, rhs = cx.temp(3, 3), cx.temp(3, 3)
        cx.issue('fill', rhs, rhs, 0.)
        for row in range(3):
            diag = rhs.rows(row, 1).cols(row)
            cx.issue('fill', diag, diag, 1.)
            target = matrix.rows(row, 1)
            cx.issue('copy', target, rhs.rows(row, 1))
            for col in range(3):
                cx.issue('copy_if', target.cols(col), world.rows(body, 1).cols(3 * row + col), dynamic.rows(body, 1))
        scale, failed = _chol.emit_factor(cx, matrix)
        _chol.emit_solve(cx, matrix, scale, rhs)
        for row in range(3):
            cx.issue('copy', inverse.rows(body, 1).cols(3 * row, 3), rhs.rows(row, 1))
        _math._release(cx, matrix, rhs, scale, failed)
    inverse = _choose(cx, dynamic, inverse)
    spin = fields['omega']
    momentum = _math.emit_mat_vec(cx, world, spin)
    net = op('sub', fields['torque'], _math.emit_cross(cx, spin, momentum))
    gravity = _conv.gather_static(cx, fields['gravity'], [0] * step.shape[0])
    accel = _math.emit_scale_add(cx, gravity, inv_mass, fields['force'])
    for name, rate in (('velocity', accel), ('omega', _math.emit_mat_vec(cx, inverse, net))):
        fields[name] = _choose(cx, dynamic, _math.emit_scale_add(cx, fields[name], step, rate), fields[name])
    return dynamic, inv_mass, inverse


def _rotation_error(cx, frames):
    op = cx.binary
    target = _math.emit_quat_mul(cx, frames[0], _math._normalize_quat(cx, cx.fields['ref_quat']))
    delta = _math.emit_quat_mul(cx, frames[1], _math.emit_quat_inv(cx, target))
    tie = delta.cols(1)
    for col in (2, 3):
        larger = op('greater', op('abs', delta.cols(col)), op('abs', tie))
        tie = cx.select(larger, delta.cols(col), tie)
    sign = cx.select(op('le', op('abs', delta.cols(0)), 0.), tie, delta.cols(0))
    delta = _choose(cx, op('lt', sign, 0.), op('neg', delta), delta)
    axis, sine = emit_normalize3(cx, delta.cols(1, 3))
    return _math._scale(cx, op('scale', emit_atan2(cx, sine, delta.cols(0)), 2.), axis)


def _blocks(cx, pairs, inv_mass, inverse, inv_dt):
    fields, op = cx.fields, cx.binary
    arms, frames, points, blocks = [], [], [], []
    for side, indices in enumerate(zip(*pairs, strict=True)):
        quat = _conv.gather_static(cx, fields['xquat'], indices)
        frame = _math.emit_quat_mul(cx, quat, fields['local_quat'].cols(4 * side, 4))
        arm = _math.emit_rotate(cx, fields['local_pos'].cols(3 * side, 3), quat)
        if not side:
            arm = op('add', arm, _math.emit_rotate(cx, fields['ref_pos'], frame))
        frames.append(frame)
        arms.append(arm)
        points.append(op('add', arm, _conv.gather_static(cx, fields['xpos'], indices)))
        zero = op('fill', arm.cols(0), 0.)
        negative = op('neg', arm)
        skew = _math._join(cx, zero, negative.cols(2), arm.cols(1), arm.cols(2), zero,
                           negative.cols(0), negative.cols(1), arm.cols(0), zero)
        angular = _conv.gather_static(cx, inverse, indices)
        coupling = _math.emit_mat_mat(cx, op('neg', skew), angular)
        blocks.append((_math.emit_mat_mat(cx, coupling, skew), coupling, angular,
                       _conv.gather_static(cx, inv_mass, indices)))
    linear, cross, angular, mass = [op('add', *parts) for parts in zip(*blocks, strict=True)]
    for col in (0, 4, 8):
        cx.issue('add', linear.cols(col), linear.cols(col), mass)
    error = _math._join(cx, op('sub', points[1], points[0]), _rotation_error(cx, frames))
    bias = _math._scale(cx, op('mul_rows', fields['beta'], inv_dt), error)
    enabled = op('mul', fields['valid'], op('lt', fields['first_step'], 0.))
    peak = linear.cols(0)
    for part, cols in ((linear, (4, 8)), (angular, (0, 4, 8))):
        for col in cols:
            peak = cx.select(op('greater', part.cols(col), peak), part.cols(col), peak)
    cutoff = op('scale', peak, 6. * 2.**-23)
    factors = []
    quadrants = (linear, cross, _math.emit_mat_t(cx, cross), angular)
    active = cx.temp(len(pairs), 1)
    for joint in range(len(pairs)):
        matrix = cx.temp(6, 6)
        for row in range(3):
            for offset, block in enumerate(quadrants):
                cx.issue('copy', matrix.rows(row + 3 * (offset // 2), 1).cols(3 * (offset % 2), 3),
                         block.rows(joint, 1).cols(3 * row, 3))
        mask = active.rows(joint, 1)
        cx.issue('copy', mask, enabled.rows(joint, 1))

        limit = cutoff.rows(joint, 1)

        def guard(column, work, flag=mask, threshold=limit):
            if column < 5:
                pivot = work.rows(column + 1, 1).cols(column + 1)
                cx.issue('mul', flag, flag, op('greater', pivot, threshold))
                cx.issue('copy', pivot, cx.select(flag, pivot, 1.))

        guard(-1, matrix)
        scale, failed = _chol.emit_factor(cx, matrix, after_column=guard)
        cx.release(failed)
        factors.append((matrix, scale))
    fields['active'] = active
    return arms, factors, bias


def _sweep(cx, pairs, iterations, inv_mass, inverse, arms, factors, bias):
    fields, op = cx.fields, cx.binary
    velocity, omega = fields['velocity'], fields['omega']
    net = _choose(cx, fields['active'], fields['warm'])
    for sweep in range(iterations + 1):
        for joint, ends in enumerate(pairs):
            total = net.rows(joint, 1)
            pair_arms = [arm.rows(joint, 1) for arm in arms]
            delta = total
            if sweep:
                speeds = []
                for body, arm in zip(ends, pair_arms, strict=True):
                    spin = omega.rows(body, 1)
                    point = op('add', velocity.rows(body, 1), _math.emit_cross(cx, spin, arm))
                    speeds.append(_math._join(cx, point, spin))
                residual = op('sub', op('sub', *speeds), bias.rows(joint, 1))
                rhs = cx.temp(6, 1)
                for row in range(6):
                    cx.issue('copy', rhs.rows(row, 1), residual.cols(row))
                _chol.emit_solve(cx, *factors[joint], rhs)
                solved = _math._join(cx, *(rhs.rows(row, 1) for row in range(6)))
                delta = _choose(cx, fields['active'].rows(joint, 1), solved)
                cx.issue('add', total, total, delta)
            for side, body in enumerate(ends):
                wrench = delta if side else op('neg', delta)
                force, moment = _math._split(wrench)
                torque = op('add', moment, _math.emit_cross(cx, pair_arms[side], force))
                linear, spin = velocity.rows(body, 1), omega.rows(body, 1)
                cx.issue('add', linear, linear, _math._scale(cx, inv_mass.rows(body, 1), force))
                cx.issue('add', spin, spin, _math.emit_mat_vec(cx, inverse.rows(body, 1), torque))
    fields['impulse'] = net


def _commit(cx, count, inv_dt):
    fields, op = cx.fields, cx.binary
    norms = [emit_normalize3(cx, part)[1] for part in _math._split(fields['impulse'])]
    load = _math._join(cx, *(op('mul_rows', norm, inv_dt) for norm in norms))
    over = _choose(cx, fields['active'], op('greater', load, fields['limits']))
    dt = _conv.gather_static(cx, fields['dt'], [0] * count)
    duration = cx.select(over, op('add', fields['duration'], _math._join(cx, dt, dt)), 0.)
    mature = cx.select(op('greater', fields['hold'], duration), op('fill', over, 0.), over)
    event = op('ge', op('add', mature.cols(0), mature.cols(1)), 1.)
    for joint in range(count):
        cx.issue('copy_if', fields['first_step'].rows(joint, 1), fields['step'], event.rows(joint, 1))
    fields.update(load=load, over=over, duration=duration, just_broken=event,
                  warm=_choose(cx, op('le', event, 0.), fields['impulse']),
                  first_time=cx.select(event, _conv.gather_static(cx, fields['time'], [0] * count),
                                       fields['first_time']),
                  first_load=_choose(cx, event, load, fields['first_load']),
                  cause=op('ge', op('add', fields['cause'], mature), 1.))


def emit(cx, pairs, iterations):
    fields = cx.fields
    for name in ('fixed', 'kinematic', 'valid', 'cause'):
        if name in fields:
            fields[name] = cx.binary('copy', fields[name])
    step = _conv.gather_static(cx, fields['dt'], [0] * fields['mass'].shape[0])
    dynamic, inv_mass, inverse = _predict(cx, step)
    fields['time'] = cx.binary('add', fields['time'], fields['dt'])
    if pairs:
        inv_dt = emit_recip(cx, fields['dt'], seed=_vector_recip, steps=0)
        blocks = _blocks(cx, pairs, inv_mass, inverse, inv_dt)
        _sweep(cx, pairs, iterations, inv_mass, inverse, *blocks)
        _commit(cx, len(pairs), inv_dt)
        for name in ('active', 'over', 'just_broken', 'cause'):
            output = cx.temp(*fields[name].shape, nl.int32)
            cx.issue('copy', output, fields[name])
            fields[name] = output
    next_step = cx.temp(1, 1, nl.int32)
    cx.ops.append(('increment', next_step.ref(), fields['step'].ref(), None))
    cx.instructions['GpSimd'] += 1
    fields['step'] = next_step
    position = _math.emit_scale_add(cx, fields['xpos'], step, fields['velocity'])
    axis, speed = emit_normalize3(cx, fields['omega'])
    delta = _math.emit_axis_angle_to_quat(cx, axis, cx.binary('mul', step, speed))
    quat = _math._normalize_quat(cx, _math.emit_quat_mul(cx, delta, fields['xquat']))
    fields['xpos'] = _choose(cx, dynamic, position, fields['xpos'])
    fields['xquat'] = _choose(cx, dynamic, quat, fields['xquat'])


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'increment':
            shape = (128, slots[left[0]].shape[1])
            nisa.tensor_scalar(dst=slots[dest[0]].reshape(shape), data=slots[left[0]].reshape(shape), op0=nl.add,
                               operand0=1, engine=nisa.engine.gpsimd)
        else:
            _chol.execute_ops(slots, ((op, dest, left, right),))


def build(nbody, body_id, G=1, *, iterations=1):
    """Specialize the topology and sweep count; all frame and history data remain inputs."""
    table = np.asarray(body_id)
    if table.ndim != 2 or table.shape[1] != 2 or not np.issubdtype(table.dtype, np.integer):
        raise ValueError('expected integer body pairs')
    pairs = table.tolist()
    if any(min(pair) < 0 or max(pair) >= nbody or pair[0] == pair[1] for pair in pairs):
        raise ValueError('expected distinct in-range bodies')
    if iterations < 1:
        raise ValueError('expected positive iterations')
    cx = _conv.Context(G)
    shapes_in = ([(nbody, width) for width in (3, 4, 3, 3, 1, 9, 3, 3)] + [(1, 3), (1, 1), (nbody, 1), (nbody, 1)]
                 + [(len(pairs), width) for width in (6, 8, 3, 4, 2, 2, 1, 1)] + [(1, 1), (1, 1)]
                 + [(len(pairs), width) for width in (6, 2, 1, 1, 2, 2)])
    for name, shape in zip(BINDING.reads, shapes_in, strict=True):
        if shape[0]:
            cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INTEGER else nl.float32)
    reads = tuple(cx.fields)
    emit(cx, pairs, iterations)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(outputs)

    def execute(inputs):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt, fixed, kinematic,
               local_pos, local_quat, ref_pos, ref_quat, limits, hold, beta, valid, step, time, warm,
               duration, first_step, first_time, first_load, cause):
        return execute((xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt, fixed, kinematic,
                        local_pos, local_quat, ref_pos, ref_quat, limits, hold, beta, valid, step, time, warm,
                        duration, first_step, first_time, first_load, cause))

    @nki.jit
    def free(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt, fixed, kinematic, step, time):
        return execute((xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt, fixed, kinematic,
                        step, time))

    input_types = tuple(np.int32 if name in _INTEGER else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel if pairs else free, shapes[:len(reads)], input_types, reads, writes)


def initial_state(nenv, njoint, dtype=np.float32):
    shape = (nenv, njoint)
    return BreakState(0, np.zeros(nenv, dtype), np.zeros((*shape, 6), dtype), np.zeros((*shape, 2), dtype),
                      np.full(shape, -1, np.int64), np.full(shape, -1, dtype), np.zeros((*shape, 2), dtype),
                      np.zeros((*shape, 2), bool))


def run(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt, body_id,
        local_pos, local_quat, ref_pos, ref_quat, limits, hold, *, state=None, beta=0, valid=True,
        iterations=1, fixed=False, kinematic=False, G=1, launch=None):
    """Pack breakable-joint arrays and launch either the NKI simulator or a supplied physical-batch runner."""
    values = locals().copy()
    nenv, nbody = xpos.shape[:2]
    count = len(body_id)
    if state is None:
        state = initial_state(nenv, count)
    if not 0 <= state.step < 2**31 - 1:
        raise ValueError('step exceeds int32 counter range')
    if state.warm.shape != (nenv, count, 6):
        raise ValueError('expected matching warm cache')
    values.update(state._asdict())
    kernel = build(nbody, body_id, G, iterations=iterations)
    batch = SimpleNamespace(nenv=nenv)
    for name, shape in zip(kernel.input_names, kernel.shapes, strict=True):
        array = np.asarray(values[name])
        if name in ('valid', 'fixed', 'kinematic', 'cause') and array.dtype != np.bool_:
            raise ValueError('expected boolean masks')
        if name in ('xpos', 'xquat', 'velocity', 'omega', 'mass', 'inertia', 'force', 'torque',
                    'local_pos', 'local_quat', 'ref_pos', 'ref_quat', 'warm') and array.dtype != np.float32:
            raise TypeError('expected float32 body, frame and warm arrays')
        tail = shape[2:]
        if name in ('time', 'dt', 'step'):
            tail = ()
        elif name == 'gravity':
            tail = (3,)
        elif name == 'inertia':
            tail = (nbody, 3, 3)
        elif name in ('local_pos', 'local_quat'):
            tail = (count, 2, shape[-1] // 2)
        elif shape[-1] == 1:
            tail = (shape[2],)
        setattr(batch, name, np.broadcast_to(array, (nenv, *tail)))
    if not (np.isfinite(batch.dt) & (batch.dt > 0)).all() or not (batch.mass >= 0).all():
        raise ValueError('expected finite positive dt and nonnegative mass')
    if count and (not (batch.limits >= 0).all() or not (batch.hold >= 0).all()):
        raise ValueError('expected nonnegative limits and hold times')
    chunks = {name: [] for name in kernel.output_names}
    for args in kernel.batches(batch):
        outputs = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
        for name, output in zip(kernel.output_names, outputs, strict=True):
            tail = output.shape[2:]
            if tail[-1] == 1:
                tail = () if name in ('step', 'time') else tail[:1]
            chunks[name].append(output.reshape(128 * G, *tail))
    result = {name: np.concatenate(parts)[:nenv] for name, parts in chunks.items()}
    if not count:
        for name, width in (('active', 1), ('impulse', 6), ('load', 2), ('over', 2), ('just_broken', 1),
                            ('warm', 6), ('duration', 2), ('first_step', 1), ('first_time', 1),
                            ('first_load', 2), ('cause', 2)):
            result[name] = np.empty((nenv, 0) if width == 1 else (nenv, 0, width), np.float32)
    for name in ('active', 'over', 'just_broken', 'cause'):
        result[name] = result[name].astype(bool)
    result['step'] = int(result['step'][0])
    result['first_step'] = result['first_step'].astype(np.int64)
    history = BreakState(*(result.pop(name) for name in BreakState._fields))
    return BreakableResult(**result, state=history)
