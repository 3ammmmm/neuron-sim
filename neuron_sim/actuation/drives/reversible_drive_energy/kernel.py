"""Reversible rotor step and gross energy totals for contiguous axis groups."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding, make_data_class


class ReversibleDriveResult(NamedTuple):
    load_torque: np.ndarray
    rotor_velocity: np.ndarray
    motor_work: np.ndarray
    load_work: np.ndarray
    kinetic_change: np.ndarray
    transmission_loss: np.ndarray
    recoverable_energy: np.ndarray
    group_supply: np.ndarray
    group_recovery: np.ndarray


BINDING = Binding('reversible_drive_energy', ('rotor_velocity', 'motor_torque', 'external_torque', 'timestep',
                  'inertia', 'gear', 'drive_efficiency', 'backdrive_efficiency', 'recovery_limit'),
                  ReversibleDriveResult._fields)
_DriveData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=_exact, steps=0)


def _choose(cx, left, right, high, low):
    mask = cx.binary('greater', left, right)
    selected = cx.select(mask, high, low)
    cx.release(mask)
    return selected


def _segments(cx, speed, dt, acceleration):
    op = cx.binary
    trial = op('mul', acceleration, dt)
    cx.issue('add', trial, speed, trial)
    zero = op('fill', speed, 0.)
    positive = op('greater', speed, zero)
    negative = op('lt', speed, 0.)
    moving = op('add', positive, negative)
    crossing = op('lt', trial, 0.)
    cx.issue('mul', crossing, crossing, positive)
    cx.issue('greater', positive, trial, zero)
    cx.issue('mul', positive, positive, negative)
    cx.issue('add', crossing, crossing, positive)
    cx.release(positive)
    cx.release(negative)
    safe = cx.select(crossing, acceleration, 1.)
    stop_time = _divide(cx, speed, safe)
    cx.release(safe)
    cx.issue('neg', stop_time, stop_time)
    first = cx.select(moving, dt, 0.)
    cx.issue('copy_if', first, stop_time, crossing)
    cx.release(stop_time)
    middle = cx.select(moving, trial, 0.)
    cx.release(trial)
    cx.release(moving)
    cx.issue('copy_if', middle, zero, crossing)
    cx.release(zero)
    cx.issue('greater', crossing, first, dt)
    cx.issue('copy_if', first, dt, crossing)
    cx.release(crossing)
    remaining = op('sub', dt, first)
    angle = op('add', speed, middle)
    cx.issue('scale', angle, angle, .5)
    cx.issue('mul', angle, angle, first)
    return first, remaining, middle, angle


def _gross(cx, first, second, zero):
    total = _choose(cx, first, zero, first, zero)
    extra = _choose(cx, second, zero, second, zero)
    cx.issue('add', total, total, extra)
    cx.release(extra)
    return total


def _reduce(cx, values, group_sizes):
    totals = cx.temp(1, len(group_sizes))
    start = 0
    for index, size in enumerate(group_sizes):
        cx.issue('sum_cols', totals.cols(index), values.cols(start, size))
        start += size
    return totals


def emit(cx, group_sizes):
    fields, op = cx.fields, cx.binary
    speed, motor, external, dt, inertia, gear, drive, back, limit = (fields[name] for name in BINDING.reads)
    ideal = _divide(cx, external, gear)
    driving = _divide(cx, ideal, drive)
    returning = op('mul', ideal, back)
    order = op('greater', driving, returning)
    lower = cx.select(order, returning, driving)
    upper = cx.select(order, driving, returning)
    for tile in (order, driving, returning):
        cx.release(tile)
    zero = op('fill', speed, 0.)
    moving = _choose(cx, speed, zero, lower, upper)
    static = op('neg', motor)
    for bound, left, right in ((lower, lower, static), (upper, static, upper)):
        outside = op('greater', left, right)
        cx.issue('copy_if', static, bound, outside)
        cx.release(outside)
        cx.release(bound)

    inverse_mass = emit_recip(cx, inertia, seed=_exact, steps=0)
    net = op('add', motor, moving)
    acceleration = op('mul', net, inverse_mass)
    first, remaining, middle, angle = _segments(cx, speed, dt, acceleration)
    cx.release(acceleration)
    restart_net = op('add', motor, static)
    end = op('mul', restart_net, inverse_mass)
    cx.release(inverse_mass)
    cx.issue('mul', end, end, remaining)
    cx.issue('add', end, middle, end)
    cx.release(middle)
    restart = op('scale', end, .5)
    cx.issue('mul', restart, restart, remaining)

    fraction = _divide(cx, remaining, dt)
    cx.release(remaining)
    reaction = op('sub', static, moving)
    cx.issue('mul', reaction, reaction, fraction)
    cx.release(fraction)
    cx.issue('add', reaction, moving, reaction)
    cx.issue('le', first, first, 0.)
    cx.issue('copy_if', reaction, static, first)
    cx.release(first)

    displacement = op('add', angle, restart)
    work = op('mul', motor, displacement)
    delivered = op('mul', ideal, displacement)
    cx.issue('neg', delivered, delivered)
    cx.release(displacement)
    cx.issue('mul', net, net, angle)
    cx.issue('mul', restart_net, restart_net, restart)
    cx.issue('add', net, net, restart_net)
    cx.release(restart_net)
    cx.issue('sub', moving, ideal, moving)
    cx.issue('sub', static, ideal, static)
    cx.release(ideal)
    cx.issue('mul', moving, moving, angle)
    cx.issue('mul', static, static, restart)
    cx.issue('add', moving, moving, static)
    cx.release(static)

    cx.issue('mul', angle, motor, angle)
    cx.issue('mul', restart, motor, restart)
    supply = _gross(cx, angle, restart, zero)
    cx.issue('neg', angle, angle)
    cx.issue('neg', restart, restart)
    braking = _gross(cx, angle, restart, zero)
    for tile in (angle, restart, zero):
        cx.release(tile)
    recovered = _choose(cx, braking, limit, limit, braking)
    cx.release(braking)
    fields.update(load_torque=reaction, rotor_velocity=end, motor_work=work, load_work=delivered,
                  kinetic_change=net, transmission_loss=moving, recoverable_energy=recovered,
                  group_supply=_reduce(cx, supply, group_sizes), group_recovery=_reduce(cx, recovered, group_sizes))
    cx.release(supply)


def build(m=None, G=1, *, nu=None, group_sizes=None):
    if m is not None:
        sizes = None if group_sizes is None else tuple(group_sizes)
        return m.cache((__name__, G, sizes), lambda: build(G=G, nu=m.nu, group_sizes=sizes))
    nu = 1 if nu is None else nu
    sizes = (nu,) if group_sizes is None else tuple(group_sizes)
    if type(nu) is not int or nu < 1 or any(type(size) is not int or size < 1 for size in sizes) or sum(sizes) != nu:
        raise ValueError('expected positive group sizes partitioning nu axes')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(1, nu)
    emit(cx, sizes)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(rotor_velocity, motor_torque, external_torque, timestep, inertia, gear,
               drive_efficiency, backdrive_efficiency, recovery_limit):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (rotor_velocity, motor_torque, external_torque, timestep, inertia, gear,
                  drive_efficiency, backdrive_efficiency, recovery_limit)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)])


def run(rotor_velocity, motor_torque, external_torque, timestep, inertia, gear,
        drive_efficiency, backdrive_efficiency, recovery_limit=np.inf, *, group_sizes=None):
    """Simulate float32 axes. By default all axes in each environment share one energy group."""
    state = tuple(map(np.asarray, (rotor_velocity, motor_torque, external_torque)))
    shape = state[0].shape
    if len(shape) != 2 or any(value.dtype != np.float32 or value.shape != shape for value in state):
        raise ValueError('expected matching float32 (nenv, nu) arrays')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a positive finite timestep')
    params = tuple(np.broadcast_to(np.asarray(value, np.float32), shape) for value in
                   (dt, inertia, gear, drive_efficiency, backdrive_efficiency, recovery_limit))
    _, mass, ratio, drive, back, limit = params
    if not all(np.isfinite(value).all() for value in (*state, mass, ratio)):
        raise ValueError('expected finite state, torques, inertia and gear')
    valid = (mass > 0) & (ratio != 0) & (limit >= 0) & (drive > 0) & (drive <= 1) & (back > 0) & (back <= 1)
    if not valid.all():
        raise ValueError('invalid drive parameters')
    sizes = (shape[1],) if group_sizes is None else tuple(group_sizes)
    kernel = build(nu=shape[1], group_sizes=sizes)
    data = _DriveData(shape[0], np.dtype(np.float32), *state, *params, *(np.empty(shape, np.float32) for _ in range(6)),
                      *(np.empty((shape[0], len(sizes)), np.float32) for _ in range(2)))
    result = kernel.simulate(data)
    return ReversibleDriveResult(*(getattr(result, name) for name in BINDING.writes))
