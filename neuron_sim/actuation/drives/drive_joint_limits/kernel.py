"""Static group topology, runtime actuator validity and bidirectional power limits."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, Model, Option, make_data_class

BINDING = Binding('drive_joint_limits',
                  ('actuator_moment', 'qvel', 'previous', 'target', 'dt', 'rise', 'fall',
                   'drive_budget', 'regen_budget', 'valid'),
                  ('actuator_velocity', 'actuator_force', 'history', 'qfrc_actuator', 'shaft_power',
                   'drive_used', 'regen_used', 'infeasible'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


def bind(actuator_moment, qvel, previous, target, dt, rise, fall, group_slots, drive_budget, regen_budget, valid=True):
    """Create segment-local Model/Data without staging any derived physical quantities."""
    moment, qvel, previous, target = map(np.asarray, (actuator_moment, qvel, previous, target))
    envs, nu, nv = moment.shape
    axes = (envs, nu)
    if any(value.dtype != np.float32 for value in (moment, qvel, previous, target)):
        raise TypeError('expected float32 inputs')
    if qvel.shape != (envs, nv) or previous.shape != axes or target.shape != axes:
        raise ValueError('inconsistent transmission or force shape')
    slots = np.asarray(group_slots)
    groups = (envs, len(slots))
    model = Model(Option(), dict(nu=nu, nv=nv), dict(group_slots=slots), {}, np.float32)

    def broadcast(value, shape):
        array = np.broadcast_to(np.asarray(value, np.float32), shape)
        if not np.isfinite(array).all() or (array < 0).any():
            raise ValueError('expected finite nonnegative time, rates and budgets')
        return array

    data = _Data(envs, np.float32, moment, qvel, previous, target, broadcast(dt, (envs,)),
                 broadcast(rise, axes), broadcast(fall, axes), broadcast(drive_budget, groups),
                 broadcast(regen_budget, groups), np.broadcast_to(np.asarray(valid, bool), axes),
                 *(np.zeros(shape, np.float32) for shape in (axes, axes, axes, qvel.shape, axes, groups, groups)),
                 np.zeros(envs, bool))
    return model, data


def _clip(cx, value, lower, upper):
    below = cx.binary('greater', lower, value)
    result = cx.select(below, lower, value)
    above = cx.binary('greater', result, upper)
    cx.issue('copy_if', result, upper, above)
    _release(cx, below, above)
    return result


def _sum(cx, terms):
    total = cx.binary('copy', terms.rows(0, 1))
    for index in range(1, terms.shape[0]):
        cx.issue('add', total, total, terms.rows(index, 1))
    return total


def _usage(cx, speed, force):
    terms = cx.binary('mul', speed, force)
    total = _sum(cx, terms)
    cx.release(terms)
    return total


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _project(cx, speed, goal, minimum, maximum, budget):
    """Rows are slots; columns solve all groups and both directions in parallel."""
    ones = cx.binary('fill', speed, 1.)
    floor = _usage(cx, speed, minimum)
    demand = _usage(cx, speed, maximum)
    failed = cx.binary('greater', floor, budget)
    tight = cx.binary('greater', demand, budget)
    room = cx.binary('greater', budget, floor)
    low = cx.select(cx.binary('mul_rows', ones, tight), minimum, maximum)
    high = cx.select(cx.binary('mul_rows', ones, room), maximum, minimum)
    adjustable = cx.binary('greater', maximum, minimum)
    denominator = cx.select(adjustable, speed, 1.)

    def narrow(trial, bisect):
        used = _usage(cx, speed, trial)
        over = cx.binary('greater', used, budget)
        fits = cx.binary('le', over, 0.)
        mask = cx.binary('mul_rows', ones, fits)
        cx.issue('copy_if', low, trial, mask)
        if bisect:
            under = cx.binary('greater', budget, used)
            cx.issue('le', over, under, 0.)
            cx.release(under)
        cx.issue('mul_rows', mask, ones, over)
        cx.issue('copy_if', high, trial, mask)
        _release(cx, mask, fits, over, used, trial)

    for bound in (maximum, minimum):
        delta = cx.select(adjustable, cx.binary('sub', goal, bound), 0.)
        events = emit_div(cx, delta, denominator, seed=_exact, steps=0)
        for index in range(speed.shape[0]):
            shift = cx.binary('mul_rows', speed, events.rows(index, 1))
            cx.issue('sub', shift, goal, shift)
            cx.issue('copy', shift.rows(index, 1), bound.rows(index, 1))
            narrow(_clip(cx, shift, low, high), False)
            cx.release(shift)
        _release(cx, delta, events)
    for _ in range(31):
        trial = cx.binary('sub', high, low)
        cx.issue('scale', trial, trial, .5)
        cx.issue('add', trial, low, trial)
        narrow(trial, True)
    return low, failed


def _pack(cx, groups, positive, negative):
    count = len(groups)
    packed = cx.temp(len(groups[0]), 2 * count)
    cx.issue('fill', packed, packed, 0.)
    for group, row in enumerate(groups):
        for slot, axis in enumerate(row):
            if axis >= 0:
                dest = packed.rows(slot, 1)
                cx.issue('copy', dest.cols(group), positive.rows(axis, 1))
                cx.issue('copy', dest.cols(group + count), negative.rows(axis, 1))
    return packed


def _positive(cx, value):
    return cx.select(cx.binary('le', value, 0.), cx.binary('fill', value, 0.), value)


def emit(cx, groups):
    """Invalid drives emit zero and retain history. An infeasible environment holds previous forces."""
    moment, qvel, previous, target, dt, rise, fall, drive, regen, valid = (cx.fields[key] for key in BINDING.reads)
    count = len(groups)
    active = cx.binary('copy', valid)
    terms = cx.binary('mul_rows', moment, qvel)
    velocity = cx.temp(*previous.shape)
    cx.issue('sum_cols', velocity, terms)
    lower = cx.binary('sub', previous, cx.binary('mul_rows', fall, dt))
    upper = cx.binary('add', previous, cx.binary('mul_rows', rise, dt))
    request = cx.select(active, _clip(cx, target, lower, upper), 0.)
    zero = cx.binary('fill', request, 0.)
    minimum = cx.binary('abs', _clip(cx, zero, lower, upper))
    sign = cx.binary('fill', request, 1.)
    cx.issue('copy_if', sign, cx.binary('fill', request, -1.), cx.binary('lt', request, 0.))
    signed = cx.binary('mul', sign, velocity)
    moving = cx.binary('greater', cx.binary('abs', request), zero)
    signed = cx.select(moving, signed, 0.)
    speed = _pack(cx, groups, _positive(cx, signed), _positive(cx, cx.binary('neg', signed)))
    magnitude = cx.binary('abs', request)
    goal = cx.binary('mul', sign, target)
    minimum = _pack(cx, groups, minimum, minimum)
    maximum = cx.select(cx.binary('le', speed, 0.), minimum, _pack(cx, groups, magnitude, magnitude))
    budget = cx.temp(1, 2 * count)
    cx.issue('copy', budget.cols(0, count), drive)
    cx.issue('copy', budget.cols(count, count), regen)
    projected, failed = _project(cx, speed, _pack(cx, groups, goal, goal), minimum, maximum, budget)
    failures = cx.temp(1, 1)
    cx.issue('sum_cols', failures, failed)
    infeasible = cx.temp(1, 1, nl.int32)
    cx.issue('greater', infeasible, failures, cx.binary('fill', failures, 0.))
    actual = cx.binary('copy', magnitude)
    for group, row in enumerate(groups):
        for slot, axis in enumerate(row):
            if axis >= 0:
                for column in (group, group + count):
                    weight = speed.rows(slot, 1).cols(column)
                    cx.issue('copy_if', actual.rows(axis, 1), projected.rows(slot, 1).cols(column), weight)
    force = cx.binary('mul', sign, actual)
    rollback = cx.binary('mul_rows', cx.binary('fill', force, 1.), failures)
    cx.issue('copy_if', force, previous, rollback)
    force = cx.select(active, force, 0.)
    history = cx.select(active, force, previous)
    power = cx.binary('mul', velocity, force)
    used = _sum(cx, _pack(cx, groups, _positive(cx, power), _positive(cx, cx.binary('neg', power))))
    load = cx.temp(1, moment.shape[1])
    for index in range(moment.shape[1]):
        products = cx.binary('mul', moment.cols(index), force)
        total = _sum(cx, products)
        cx.issue('copy', load.cols(index), total)
        _release(cx, products, total)
    return (velocity, force, history, load, power, cx.binary('copy', used.cols(0, count)),
            cx.binary('copy', used.cols(count, count)), infeasible)


def build(m=None, G=1, *, group_slots=None, nv=None):
    slots = np.asarray(m.group_slots if group_slots is None and m is not None else group_slots)
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or (slots < -1).any():
        raise ValueError('expected integer group_slots with -1 padding')
    axes = slots[slots >= 0]
    nu = len(axes)
    if not nu or nu != getattr(m, 'nu', nu) or set(axes) != set(range(nu)):
        raise ValueError('group_slots must partition all actuators')
    groups = tuple(tuple(map(int, row)) for row in slots)
    if m is not None:
        nv = m.nv if nv is None else nv
        return m.cache((__name__, G, groups, nv), lambda: build(G=G, group_slots=groups, nv=nv))
    if not isinstance(nv, int) or nv <= 0:
        raise ValueError('expected positive nv')
    cx = Context(G)
    sizes = ((nu, nv), (1, nv), (nu, 1), (nu, 1), (1, 1), (nu, 1), (nu, 1), (1, len(groups)), (1, len(groups)))
    inputs = [cx.temp(*size) for size in sizes] + [cx.temp(nu, 1, nl.int32)]
    cx.fields.update(zip(BINDING.reads, inputs, strict=True))
    indices = tuple(tile.slot for tile in emit(cx, groups))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(actuator_moment, qvel, previous, target, dt, rise, fall, drive_budget, regen_budget, valid):
        buffers = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        args = (actuator_moment, qvel, previous, target, dt, rise, fall, drive_budget, regen_budget, valid)
        for idx in range(len(args)):
            nisa.dma_copy(dst=buffers[idx], src=args[idx])
        execute_ops(buffers, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=buffers[idx])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:len(inputs)], (np.float32,) * len(sizes) + (np.int32,))
