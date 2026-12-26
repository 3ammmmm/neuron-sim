"""Standalone fixed-Jacobian TGS drives with a signed whole-step budget."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('tgs_joint_motor_budget',
                  ('qpos', 'qvel', 'inv_mass', 'jacobian', 'target_pos', 'target_speed', 'kp', 'kd',
                   'max_force', 'limits', 'timestep'),
                  ('qpos', 'qvel', 'target', 'impulse', 'limit_impulse', 'active', 'no_response'))


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _dot(cx, rows, vector, dst):
    product = cx.binary('mul_rows' if rows.shape[0] != vector.shape[0] else 'mul', rows, vector)
    cx.issue('sum_cols', dst, product)
    cx.release(product)


def _clip(cx, value, low, high):
    mask = cx.binary('greater', low, value)
    cx.issue('copy_if', value, low, mask)
    cx.issue('greater', mask, value, high)
    cx.issue('copy_if', value, high, mask)
    cx.release(mask)


def _scan_row(cx, velocity, axis, push, mass, inverse, goal, minimum, maximum, slow, fast, total, stop):
    free = cx.temp(1, 1)
    _dot(cx, axis, velocity, free)
    old = cx.binary('mul', mass, stop)
    cx.issue('sub', free, free, old)
    cx.release(old)
    motor = cx.binary('sub', goal, free)
    cx.issue('mul', motor, motor, inverse)
    cx.issue('add', motor, total, motor)
    _clip(cx, motor, minimum, maximum)
    delta = cx.binary('sub', motor, total)
    cx.issue('copy', total, motor)
    cx.release(motor)
    driven = cx.binary('mul', mass, delta)
    cx.issue('add', driven, free, driven)
    cx.release(free)
    reaction = cx.binary('copy', driven)
    _clip(cx, reaction, slow, fast)
    cx.issue('sub', reaction, reaction, driven)
    cx.issue('mul', reaction, reaction, inverse)
    cx.issue('sub', driven, reaction, stop)
    cx.issue('copy', stop, reaction)
    cx.release(reaction)
    cx.issue('add', delta, delta, driven)
    for col in range(velocity.shape[1]):
        cx.issue('mul', driven, push.cols(col), delta)
        cx.issue('add', velocity.cols(col), velocity.cols(col), driven)
    cx.release(driven)
    cx.release(delta)


def emit(cx, qpos, qvel, inv_mass, jacobian, target_pos, target_speed, kp, kd, max_force, limits,
         timestep, substeps, iterations):
    """Update the borrowed state in place; return state and owned traces in Binding order."""
    motors, dofs = jacobian.shape
    push = cx.temp(motors, dofs)
    for col in range(dofs):
        _dot(cx, jacobian, inv_mass.rows(col, 1), push.cols(col))
    mass = cx.temp(motors, 1)
    _dot(cx, jacobian, push, mass)
    dead = cx.temp(motors, 1, nl.int32)
    cx.issue('le', dead, mass, 0.)
    live = cx.binary('le', dead, 0.)
    inverse = emit_recip_or(cx, mass, live, 0., seed=_vector_recip, steps=0)
    cx.release(live)
    budget = cx.binary('mul_rows', max_force, timestep)
    negative = cx.binary('neg', budget)
    duration = cx.binary('scale', timestep, 1. / substeps)
    rate = emit_recip(cx, duration, seed=_vector_recip, steps=0)
    total = cx.binary('fill', mass, 0.)
    target, impulse, limit_impulse = (cx.temp(motors, substeps) for _ in range(3))
    active = cx.temp(motors, 2 * substeps, nl.int32)
    for step in range(substeps):
        position, speed = cx.temp(motors, 1), cx.temp(motors, 1)
        _dot(cx, jacobian, qpos, position)
        _dot(cx, jacobian, qvel, speed)
        goal = cx.binary('sub', target_pos, position)
        cx.issue('mul', goal, kp, goal)
        cx.issue('add', goal, target_speed, goal)
        cx.issue('mul', speed, kd, speed)
        cx.issue('sub', goal, goal, speed)
        cx.release(speed)
        cx.issue('copy', target.cols(step), goal)
        margin = cx.binary('abs', position)
        cx.issue('offset', margin, margin, 1.)
        cx.issue('scale', margin, margin, 2.**-21)
        slow = cx.binary('sub', position, limits.cols(0))
        fast = cx.binary('sub', limits.cols(1), position)
        cx.release(position)
        for side, gap in enumerate((slow, fast)):
            outside = cx.binary('greater', gap, margin)
            cx.issue('le', active.cols(2 * step + side), outside, 0.)
            cx.release(outside)
        cx.release(margin)
        minimum = cx.select(active.cols(2 * step), total, negative)
        maximum = cx.select(active.cols(2 * step + 1), total, budget)
        cx.issue('neg', slow, slow)
        cx.issue('mul_rows', slow, slow, rate)
        cx.issue('mul_rows', fast, fast, rate)
        _clip(cx, goal, slow, fast)
        stop = limit_impulse.cols(step)
        cx.issue('fill', stop, stop, 0.)
        fields = (jacobian, push, mass, inverse, goal, minimum, maximum, slow, fast, total, stop)
        for _ in range(iterations):
            for row in range(motors):
                _scan_row(cx, qvel, *(field.rows(row, 1) for field in fields))
        for tile in (minimum, maximum, slow, fast, goal):
            cx.release(tile)
        cx.issue('copy', impulse.cols(step), total)
        for col in range(dofs):
            change = cx.binary('mul', qvel.cols(col), duration)
            cx.issue('add', qpos.cols(col), qpos.cols(col), change)
            cx.release(change)
    for tile in (push, mass, inverse, budget, negative, duration, rate, total):
        cx.release(tile)
    return qpos, qvel, target, impulse, limit_impulse, active, dead


def build(m=None, G=1, *, ndof=1, nmotor=1, substeps=1, iterations=1):
    """Specialize dimensions and scan counts; timestep remains a batched input."""
    sizes = (ndof, nmotor, substeps, iterations)
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive integer dimensions and counts')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, ndof=ndof, nmotor=nmotor,
                                                         substeps=substeps, iterations=iterations))
    cx = _conv.Context(G)
    tails = [(1, ndof), (1, ndof), (ndof, ndof), (nmotor, ndof), *[(nmotor, 1)] * 5, (nmotor, 2), (1, 1)]
    inputs = [cx.temp(*tail) for tail in tails]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, substeps, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(qpos, qvel, inv_mass, jacobian, target_pos, target_speed, kp, kd, max_force, limits, timestep):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        sources = (qpos, qvel, inv_mass, jacobian, target_pos, target_speed, kp, kd, max_force, limits, timestep)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            result.append(dest)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)])
