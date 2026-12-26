"""Resident fixed-order motor and unilateral stop sweeps on shared axes."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('pgs_motor_limit',
                  ('qpos', 'qvel', 'inv_inertia', 'target', 'torque_limit', 'limits', 'enabled', 'dt'),
                  ('impulse', 'active', 'qvel', 'work'))


def _submit(cx, speed, response, inverse, goal, live, old, lower, upper, work):
    trial = cx.binary('sub', goal, speed)
    cx.issue('mul', trial, trial, inverse)
    cx.issue('add', trial, old, trial)
    if lower is not None:
        below = cx.binary('greater', lower, trial)
        cx.issue('copy_if', trial, lower, below)
        cx.release(below)
    if upper is not None:
        above = cx.binary('greater', trial, upper)
        cx.issue('copy_if', trial, upper, above)
        cx.release(above)
    new = cx.select(live, trial, 0.)
    cx.release(trial)
    delta = cx.binary('sub', new, old)
    cx.issue('copy', old, new)
    cx.release(new)
    updated = cx.binary('mul', response, delta)
    cx.issue('add', updated, speed, updated)
    if work is not None:
        total = cx.binary('add', speed, updated)
        cx.issue('mul', total, delta, total)
        cx.issue('scale', total, total, .5)
        cx.issue('add', work, work, total)
        cx.release(total)
    cx.issue('copy', speed, updated)
    cx.release(updated)
    cx.release(delta)


def emit(cx, qpos, qvel, inv_inertia, target, torque_limit, limits, enabled, dt, motor_axis, iterations):
    """Borrow frame tiles. Absent motor ports and their work result are None."""
    motors = len(motor_axis)
    axes = motor_axis + tuple(axis for axis in range(qvel.shape[1]) for _ in range(2))
    impulse = cx.binary('fill', enabled, 0.)
    velocity = cx.binary('copy', qvel)
    work = cx.binary('fill', target, 0.) if motors else None
    active = cx.temp(*enabled.shape, nl.int32)
    if not iterations:
        cx.issue('fill', active, active, 0)
        return impulse, active, velocity, work

    zero = cx.binary('fill', dt, 0.)
    zeros = cx.binary('fill', inv_inertia, 0.)
    positive = cx.binary('greater', inv_inertia, zeros)
    cx.release(zeros)
    response = cx.select(positive, inv_inertia, 1.)
    inverse = emit_recip(cx, response, seed=_vector_recip, steps=0)
    rate = emit_recip(cx, dt, seed=_vector_recip, steps=0)
    live = cx.binary('fill', enabled, 0.)
    goals = cx.temp(*enabled.shape)
    bounds = []
    for row, axis in enumerate(axes):
        cx.issue('copy_if', live.cols(row), positive.cols(axis), enabled.cols(row))
        goal = goals.cols(row)
        if row < motors:
            cx.issue('copy', goal, target.cols(row))
            budget = cx.binary('mul', torque_limit.cols(row), dt)
            bounds.append((cx.binary('neg', budget), budget))
        else:
            side = row - motors
            cx.issue('sub', goal, limits.cols(side), qpos.cols(axis))
            cx.issue('mul', goal, goal, rate)
            bounds.append((None, zero) if side % 2 else (zero, None))
    cx.release(rate)
    cx.release(positive)
    for _ in range(iterations):
        for row, axis in enumerate(axes):
            _submit(cx, velocity.cols(axis), response.cols(axis), inverse.cols(axis), goals.cols(row),
                    live.cols(row), impulse.cols(row), *bounds[row], work.cols(row) if row < motors else None)
    for lower, upper in bounds[:motors]:
        cx.release(lower)
        cx.release(upper)
    for tile in (zero, response, inverse, goals, live):
        cx.release(tile)
    magnitude = cx.binary('abs', impulse)
    zeros = cx.binary('fill', impulse, 0.)
    cx.issue('greater', active, magnitude, zeros)
    cx.release(zeros)
    cx.release(magnitude)
    return impulse, active, velocity, work


def build(m=None, G=1, *, naxis, motor_axis, iterations):
    """Specialize topology and sweep count only, as for the scalar PGS leaf."""
    motor_axis = tuple(motor_axis)
    if type(naxis) is not int or naxis < 1 or type(iterations) is not int or iterations < 0:
        raise ValueError('expected positive naxis and nonnegative integer iterations')
    if any(not (type(axis) is int or isinstance(axis, np.integer)) or not 0 <= axis < naxis for axis in motor_axis):
        raise ValueError('invalid motor axis')
    motor_axis = tuple(map(int, motor_axis))
    if m is not None:
        return m.cache((__name__, G, naxis, motor_axis, iterations),
                       lambda: build(G=G, naxis=naxis, motor_axis=motor_axis, iterations=iterations))
    cx = _conv.Context(G)
    motors = len(motor_axis)
    widths = (naxis, naxis, naxis, motors, motors, 2 * naxis, motors + 2 * naxis, 1)
    inputs = tuple(cx.temp(1, width, nl.int32 if name == 'enabled' else nl.float32) if width else None
                   for name, width in zip(BINDING.reads, widths, strict=True))
    reads = tuple(name for name, tile in zip(BINDING.reads, inputs, strict=True) if tile is not None)
    results = emit(cx, *inputs, motor_axis, iterations)
    outputs = tuple(tile.slot for tile in results if tile is not None)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(outputs)

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6=None, arg7=None):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7)
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        arrays = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            arrays.append(out)
        return tuple(arrays)

    kinds = tuple(np.int32 if name == 'enabled' else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(reads)], kinds, reads, BINDING.writes[:len(outputs)])
