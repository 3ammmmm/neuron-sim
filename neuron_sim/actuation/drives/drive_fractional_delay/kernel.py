"""One-frame timestamp ring and selectable actuator dynamics on resident tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.actuation.core.action_delay_batch import kernel as action_delay_batch
from neuron_sim.actuation.core.actuator_second_order import kernel as actuator_second_order
from neuron_sim.actuation.drives.drive_lag import kernel as drive_lag
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class

_RING = ('history_time', 'history_ctrl', 'cursor', 'length')
_INT = ('cursor', 'length', 'linear', 'enabled', 'second_order', 'reset')
BINDING = Binding(
    'drive_fractional_delay',
    _RING + ('time', 'ctrl', 'delay', 'timestep', 'act', 'act_dot', 'actrange', 'gain', 'bias',
             'actuator_moment', 'linear', 'second_order', 'tau_rise', 'tau_release', 'ctrlrange',
             'omega', 'damping', 'enabled', 'reset'),
    _RING + ('delayed_ctrl', 'act', 'act_dot', 'actuator_force', 'qfrc_actuator'))
_FIELDS = BINDING.reads + ('delayed_ctrl', 'actuator_force', 'qfrc_actuator')
_Data = make_data_class(_FIELDS)


def _record(cx):
    fields = cx.fields
    stamps, values, cursor, length = (fields[name] for name in _RING)
    now, ctrl = fields['time'], fields['ctrl']
    capacity, nu = stamps.shape[0], ctrl.shape[0]

    def integer(op, dst, src, operand):
        cx.ops.append((op, dst.ref(), src.ref(), operand))
        cx.instructions['Vector' if op == 'equal' else 'GpSimd'] += 1

    latest = cx.binary('copy', now)
    mask = cx.temp(1, 1)
    for index in range(capacity):
        integer('equal', mask, cursor, (index + 1) % capacity)
        cx.issue('copy_if', latest, stamps.rows(index, 1), mask)
    valid = cx.binary('ge', length, 1)
    restart = cx.binary('greater', latest, now)
    cx.issue('mul', restart, restart, valid)
    one = cx.binary('fill', now, 1.)
    cx.issue('copy_if', restart, one, fields['reset'])
    cx.issue('greater', mask, now, latest)
    cx.issue('add', mask, mask, restart)
    replace = cx.binary('le', mask, 0.)
    cx.issue('mul', replace, replace, valid)
    cx.release(latest)
    cx.release(valid)
    zero = cx.temp(1, 1, nl.int32)
    cx.issue('fill', zero, zero, 0)
    for tile in (cursor, length):
        cx.issue('copy_if', tile, zero, restart)
    slot = cx.temp(1, 1, nl.int32)
    integer('increment', slot, cursor, -1)
    integer('equal', mask, slot, -1)
    end = cx.temp(1, 1, nl.int32)
    cx.issue('fill', end, end, capacity - 1)
    cx.issue('copy_if', slot, end, mask)
    cx.issue('copy_if', cursor, slot, replace)
    integer('increment', slot, length, 1)
    integer('equal', mask, length, capacity)
    cx.issue('add', mask, mask, replace)
    cx.issue('le', mask, mask, 0.)
    cx.issue('copy_if', length, slot, mask)
    for tile in (replace, end, slot, one):
        cx.release(tile)

    ones = cx.binary('fill', ctrl, 1.)
    reset = cx.binary('mul_rows', ones, restart)
    blank = cx.binary('fill', ctrl, 0.)
    lanes = cx.temp(nu, 1)
    for index in range(capacity):
        stamp, sample = stamps.rows(index, 1), values.rows(index * nu, nu)
        cx.issue('copy_if', stamp, blank.rows(0, 1), restart)
        cx.issue('copy_if', sample, blank, reset)
        integer('equal', mask, cursor, index)
        cx.issue('copy_if', stamp, now, mask)
        cx.issue('mul_rows', lanes, ones, mask)
        cx.issue('copy_if', sample, ctrl, lanes)
    integer('increment', cursor, cursor, 1)
    integer('equal', mask, cursor, capacity)
    cx.issue('copy_if', cursor, zero, mask)
    start = cx.temp(1, 1, nl.int32)
    integer('difference', start, cursor, length.ref())
    for tile in (mask, zero, restart, blank, lanes, ones):
        cx.release(tile)
    return start, reset


def _sample(cx, start):
    fields = cx.fields
    stamps, values, cursor, _ = (fields[name] for name in _RING)
    ctrl, delayed = fields['ctrl'], fields['delayed_ctrl']
    capacity, nu = stamps.shape[0], ctrl.shape[0]
    ones = cx.binary('fill', ctrl, 1.)
    high = cx.binary('mul_rows', ones, fields['time'])
    upper = cx.binary('copy', ctrl)
    query = cx.binary('sub', high, fields['delay'])
    low = cx.binary('copy', high)
    cx.issue('copy', delayed, ctrl)
    missing = cx.binary('copy', ones)
    for index in range(capacity):
        inside = cx.binary('le', start, index)
        before = cx.binary('ge', cursor, index + 1)
        wrapped = cx.binary('le', start, index - capacity)
        cx.issue('mul', inside, inside, before)
        cx.issue('add', inside, inside, wrapped)
        stamp = cx.binary('mul_rows', ones, stamps.rows(index, 1))
        sample = values.rows(index * nu, nu)
        later = cx.binary('greater', stamp, query)
        take = cx.binary('greater', high, stamp)
        cx.issue('mul', take, take, later)
        cx.issue('mul_rows', take, take, inside)
        cx.issue('copy_if', high, stamp, take)
        cx.issue('copy_if', upper, sample, take)
        cx.issue('le', later, later, 0.)
        cx.issue('greater', take, stamp, low)
        cx.issue('add', take, take, missing)
        cx.issue('mul', take, take, later)
        cx.issue('mul_rows', take, take, inside)
        cx.issue('copy_if', low, stamp, take)
        cx.issue('copy_if', delayed, sample, take)
        cx.issue('le', take, take, 0.)
        cx.issue('mul', missing, missing, take)
        for tile in (inside, before, wrapped, stamp, later, take):
            cx.release(tile)
    cx.issue('copy_if', delayed, upper, missing)
    cx.issue('copy_if', low, high, missing)
    blend = cx.binary('greater', query, low)
    interpolate = cx.select(fields['linear'], blend, 0.)
    cx.issue('sub', high, high, low)
    cx.issue('sub', query, query, low)
    denominator = cx.select(interpolate, high, 1.)
    weight = prim_recip.emit_div(cx, query, denominator)
    cx.issue('sub', upper, upper, delayed)
    cx.issue('mul', upper, upper, weight)
    cx.issue('add', upper, delayed, upper)
    cx.issue('copy_if', delayed, upper, interpolate)
    for tile in (start, ones, high, low, upper, missing, query, blend, interpolate, denominator, weight):
        cx.release(tile)


def emit(cx, model=None, constants=()):
    start, reset = _record(cx)
    _sample(cx, start)
    fields = cx.fields
    second = fields['second_order']
    act, speed, force = (fields[name] for name in ('act', 'act_dot', 'actuator_force'))
    first_act = cx.binary('copy', act)
    first_force = cx.temp(*act.shape)
    cx.fields = dict(fields, ctrl=fields['delayed_ctrl'], reset=reset, act=first_act, actuator_force=first_force)
    drive_lag.emit(cx, model)
    enabled = cx.binary('ge', fields['enabled'], 1)
    active = cx.select(second, enabled, 0.)
    omega = cx.select(second, fields['omega'], 1.)
    damping = cx.select(second, fields['damping'], 1.)
    cx.fields = dict(fields, ctrl=fields['delayed_ctrl'], reset=reset, enabled=active, omega=omega, damping=damping)
    actuator_second_order.emit(cx, model, constants)
    cx.fields = fields
    cx.issue('copy_if', first_act, act, second)
    cx.issue('copy', act, first_act)
    cx.issue('fill', first_act, first_act, 0.)
    cx.issue('copy_if', first_act, speed, second)
    cx.issue('copy', speed, first_act)
    first = cx.binary('le', second, 0)
    cx.issue('mul', first, first, enabled)
    cx.issue('fill', first_act, first_act, 0.)
    cx.issue('copy_if', first_force, first_act, second)
    moment, total = fields['actuator_moment'], fields['qfrc_actuator']
    for axis in range(moment.shape[1]):
        terms = cx.select(first, moment.cols(axis), 0.)
        cx.issue('mul', terms, terms, first_force)
        subtotal = cx.binary('copy', terms.rows(0, 1))
        for drive in range(1, moment.shape[0]):
            cx.issue('add', subtotal, subtotal, terms.rows(drive, 1))
        cx.issue('add', total.cols(axis), total.cols(axis), subtotal)
        cx.release(subtotal)
        cx.release(terms)
    cx.issue('copy_if', first_force, force, second)
    cx.issue('copy', force, first_force)
    for tile in (first, active, first_act, first_force, reset, enabled, omega, damping):
        cx.release(tile)


def build(m=None, G=1, *, nu=None, nv=None, capacity=None):
    if m is not None:
        size = m.capacity if capacity is None else capacity
        return m.cache((__name__, G, size), lambda: build(G=G, nu=m.nu, nv=m.nv, capacity=size))
    if not all(isinstance(size, int) and size > 0 for size in (nu, nv, capacity)):
        raise ValueError('expected positive nu, nv and capacity')
    cx = _conv.Context(G)
    sizes = dict(history_time=(capacity, 1), history_ctrl=(capacity * nu, 1), cursor=(1, 1), length=(1, 1),
                 time=(1, 1), reset=(1, 1), actrange=(nu, 2), ctrlrange=(nu, 2), actuator_moment=(nu, nv),
                 qfrc_actuator=(1, nv))
    for name in _FIELDS:
        cx.fields[name] = cx.temp(*sizes.get(name, (nu, 1)), dtype=nl.int32 if name in _INT else nl.float32)
    emit(cx, m)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(history_time, history_ctrl, cursor, length, time, ctrl, delay, timestep, act, act_dot, actrange,
               gain, bias, actuator_moment, linear, second_order, tau_rise, tau_release, ctrlrange, omega, damping,
               enabled, reset):
        inputs = (history_time, history_ctrl, cursor, length, time, ctrl, delay, timestep, act, act_dot, actrange,
                  gain, bias, actuator_moment, linear, second_order, tau_rise, tau_release, ctrlrange, omega, damping,
                  enabled, reset)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        action_delay_batch._execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)


def bind(history, time, ctrl, delay, timestep, act, act_dot, actrange, gain, bias, actuator_moment,
         *, linear, second_order, tau_rise, tau_release, ctrlrange, omega, damping, enabled=True, reset=False):
    """Pack the standalone float32 ports; no time or mode selection happens here."""
    nenv, nu = ctrl.shape
    stamps, samples, cursor, length = history
    capacity = stamps.shape[1]
    if not capacity or stamps.shape != (nenv, capacity) or samples.shape != (nenv, capacity, nu):
        raise ValueError('incompatible history')
    for index, limit in ((cursor, capacity - 1), (length, capacity)):
        if index.shape != (nenv,) or index.dtype.kind not in 'iu' or (index < 0).any() or (index > limit).any():
            raise ValueError('invalid ring index')
    if act.shape != ctrl.shape or act_dot.shape != ctrl.shape or actuator_moment.shape[:2] != ctrl.shape:
        raise ValueError('incompatible state or moment')
    if actuator_moment.ndim != 3 or any(value.dtype != np.float32 for value in (
            stamps, samples, ctrl, act, act_dot, actuator_moment, actrange, gain, bias, tau_rise, tau_release,
            ctrlrange, omega, damping)):
        raise ValueError('expected float32 fields')
    for param in (gain, bias, tau_rise, tau_release, omega, damping):
        if param.shape != (nu,):
            raise ValueError('expected one parameter per drive')
    if actrange.shape != (nu, 2) or ctrlrange.shape != (nu, 2):
        raise ValueError('expected range pairs')
    time = np.broadcast_to(np.asarray(time, np.float32), (nenv,))
    delay = np.broadcast_to(np.asarray(delay, np.float32), ctrl.shape)
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt < 0 or not np.isfinite(time).all() or not np.isfinite(delay).all():
        raise ValueError('invalid time, timestep or delay')
    if (delay < 0).any():
        raise ValueError('negative delay')
    linear, enabled = (np.broadcast_to(mask, ctrl.shape) for mask in (linear, enabled))
    second = np.broadcast_to(second_order, (nu,))
    reset = np.broadcast_to(reset, (nenv,))
    if any(mask.dtype != np.bool_ for mask in (linear, second, enabled, reset)):
        raise ValueError('expected boolean masks')

    def expand(value):
        return np.broadcast_to(value, (nenv, *value.shape))

    return _Data(nenv, np.float32, stamps, samples, cursor.astype(np.int32), length.astype(np.int32), time, ctrl,
                 delay, np.broadcast_to(dt, ctrl.shape), act, act_dot, expand(actrange), expand(gain), expand(bias),
                 actuator_moment, linear, expand(second), expand(tau_rise), expand(tau_release), expand(ctrlrange),
                 expand(omega), expand(damping), enabled, reset, np.empty_like(ctrl), np.empty_like(ctrl),
                 np.empty((nenv, actuator_moment.shape[2]), np.float32))
