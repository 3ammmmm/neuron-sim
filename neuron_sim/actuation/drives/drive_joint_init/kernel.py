"""Device-side snapshot join and atomic electrothermal drive initialization."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding


class DriveState(NamedTuple):
    current: np.ndarray
    temperature: np.ndarray
    energy: np.ndarray


class DriveSnapshot(NamedTuple):
    env_id: np.ndarray
    episode: np.ndarray
    state: DriveState


class JointInitResult(NamedTuple):
    initial: DriveState
    history: DriveSnapshot
    voltage: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    copper_loss: np.ndarray
    electrical_power: np.ndarray
    bus_power: np.ndarray
    bad_env: np.ndarray


_MOTOR = ('resistance', 'inductance', 'torque_constant', 'current_limit', 'ambient',
          'heat_capacity', 'conductance', 'onset', 'cutoff')
_BUS = ('capacity', 'voltage_limit', 'drive_budget', 'regen_budget')
BINDING = Binding('drive_joint_init', ('previous', 'episode', 'mode', 'actuator_moment', 'qvel', 'voltage',
                                       'group', 'timestep', *_MOTOR, *_BUS, 'point', 'history'),
                  JointInitResult._fields)


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'expand':
            dst = _conv._view(slots, dest)
            nisa.tensor_copy(dst=dst, src=_conv._view(slots, left).broadcast(right, dst.shape[right]),
                             engine=nisa.vector_engine)
        elif op in ('min', 'max', 'eq'):
            func = nl.minimum if op == 'min' else (nl.maximum if op == 'max' else nl.equal)
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def emit(cx, group, supplies, dofs):
    motors = len(group)
    local, targets, history = (cx.fields[key] for key in ('local', 'targets', 'history'))
    offset = 0

    def read(size):
        nonlocal offset
        tile = local.rows(offset, size)
        offset += size
        return tile

    def expand(tile, size, axis=2):
        if tile.shape[axis - 2] == size:
            return tile
        shape = list(tile.shape)
        shape[axis - 2] = size
        result = cx.temp(*shape)
        cx.ops.append(('expand', result.ref(), tile.ref(), axis))
        cx.instructions['Vector'] += 1
        return result

    def pair(op, left, right):
        dst = cx.temp(*left.shape)
        cx.ops.append((op, dst.ref(), left.ref(), right.ref()))
        cx.instructions['Vector'] += 1
        return dst

    binary, choose = cx.binary, cx.select

    def add(left, right):
        return binary('add', left, right)

    def sub(left, right):
        return binary('sub', left, right)

    def mul(left, right):
        return binary('mul', left, right)

    def gt(left, right):
        return binary('greater', left, right)

    def neg(value):
        return binary('neg', value)

    def zero(value):
        return binary('le', value, 0.)

    def total(tile):
        result = tile.rows(0, 1)
        for index in range(1, tile.shape[0]):
            result = add(result, tile.rows(index, 1))
        return result

    def pack(fields):
        result = cx.temp(sum(field.shape[0] for field in fields), 1)
        start = 0
        for field in fields:
            cx.issue('copy', result.rows(start, field.shape[0]), field)
            start += field.shape[0]
        return result

    def reduce_cols(field, op='sum_cols'):
        result = cx.temp(field.shape[0], 1)
        cx.issue(op, result, field)
        return result

    identity = read(4)

    def matches(table):
        keys = expand(identity, table.shape[1], 3)
        equal = pair('eq', table.rows(0, 4), keys)
        mask = binary('ge', total(equal), 4.)
        unique = pair('eq', reduce_cols(mask), binary('fill', identity.rows(0, 1), 1.))
        return mask, unique

    _, unique = matches(targets)
    match, found = matches(history)
    payload = history.rows(4, history.shape[0] - 4)
    saved = reduce_cols(choose(expand(match, payload.shape[0]), payload, float('inf')), 'min_cols')
    old_ep = [read(supplies) for _ in range(4)]
    episode = [read(supplies) for _ in range(4)]
    mode = read(supplies)
    widths = (motors, motors, supplies)
    previous = [read(size) for size in widths]
    point = [read(size) for size in widths]
    moment = [read(motors) for _ in range(dofs)]
    speed = read(dofs) if dofs else None
    voltage = read(motors)
    dt = read(1)
    selected = zero(pair('eq', mode, binary('fill', mode, 0.)))
    advancing = binary('ge', total(selected), 1.)
    active = _conv.gather_static(cx, selected, group)
    errors = {}

    def reject(mask, *conditions):
        combined = conditions[0]
        for condition in conditions[1:]:
            combined = add(combined, condition)
        error = mul(mask, combined)
        width = error.shape[0]
        errors[width] = add(errors[width], error) if width in errors else error

    def finite(value):
        return binary('lt', binary('abs', value), float('inf'))

    def checked(mask, field, default=0.):
        valid = finite(field)
        reject(mask, zero(valid))
        return choose(mul(mask, valid), field, default)

    def kind(code):
        return pair('eq', mode, binary('fill', mode, float(code)))

    cold, specified, restore = map(kind, (1, 2, 3))
    reject(advancing, zero(unique), binary('lt', identity.rows(3, 1), 0.))
    reject(selected, binary('lt', mode, 1.), binary('ge', mode, 4.), binary('lt', episode[3], 0.))
    reject(restore, zero(expand(found, supplies)), *(zero(pair('eq', word, saved.rows(index * supplies, supplies)))
                                                     for index, word in enumerate(episode)))
    resistance, inductance, constant, limit, ambient, thermal, conductance, onset, cutoff = (
        checked(active, read(motors), 1.) for _ in _MOTOR)
    capacity, volts, draw, regen = (checked(selected, read(supplies)) for _ in _BUS)
    reject(active, zero(resistance), binary('lt', inductance, 0.), binary('lt', constant, 0.),
           binary('lt', limit, 0.), binary('lt', ambient, -273.15), zero(thermal), binary('lt', conductance, 0.),
           zero(gt(cutoff, onset)))
    reject(selected, binary('lt', capacity, 0.), zero(volts), binary('lt', draw, 0.), binary('lt', regen, 0.))

    def motors_of(field):
        return _conv.gather_static(cx, field, group)

    initial = []
    base = 4 * supplies
    for index, reset in enumerate((binary('fill', ambient, 0.), ambient, capacity)):
        cold_mask, point_mask = (cold, specified) if index == 2 else (motors_of(cold), motors_of(specified))
        old = saved.rows(base, widths[index])
        source = choose(cold_mask, reset, choose(point_mask, point[index], old))
        initial.append(checked(selected if index == 2 else active, source))
        base += widths[index]
    current, start, energy = initial
    magnitude = binary('abs', current)
    reject(active, gt(magnitude, limit), binary('lt', start, -273.15))
    reject(selected, binary('lt', energy, 0.), gt(energy, capacity))

    def clip(value, lower, upper):
        return pair('min', upper, pair('max', lower, value))

    def totals(value):
        result = binary('fill', capacity, 0.)
        _conv.scatter_add_static(cx, result, group, value)
        return result

    def divide(value, denominator):
        return emit_div(cx, value, choose(zero(denominator), binary('fill', denominator, 1.), denominator))

    def response(exponent):
        decay = emit_exp(cx, neg(exponent))
        small = pair('min', exponent, binary('fill', exponent, .125))
        polynomial = binary('fill', small, -1 / 720)
        for coefficient in (1 / 120, -1 / 24, 1 / 6, -.5, 1.):
            polynomial = binary('offset', mul(small, polynomial), coefficient)
        rise = choose(binary('le', exponent, .125), mul(small, polynomial), binary('offset', neg(decay), 1.))
        return decay, rise

    vmax = motors_of(volts)
    applied = clip(checked(active, voltage), neg(vmax), vmax)
    velocity = binary('fill', current, 0.)
    arms = []
    for index, column in enumerate(moment):
        arm = choose(active, column, 0.)
        arms.append(arm)
        velocity = add(velocity, mul(arm, expand(choose(advancing, speed.rows(index, 1), 0.), motors)))
    fraction = divide(sub(cutoff, start), sub(cutoff, onset))
    available = mul(limit, clip(fraction, binary('fill', limit, 0.), binary('fill', limit, 1.)))
    reject(motors_of(specified), gt(magnitude, available))
    bus_dt, motor_dt = expand(dt, supplies), expand(dt, motors)
    empty, full = divide(energy, bus_dt), divide(sub(capacity, energy), bus_dt)
    draw, regen = pair('min', draw, empty), pair('min', regen, full)
    entry = totals(mul(applied, current))
    reject(specified, gt(entry, draw), gt(neg(regen), entry))
    steady = divide(sub(applied, mul(constant, velocity)), resistance)
    decay, rise = response(divide(mul(resistance, motor_dt), inductance))
    transient = add(mul(current, decay), mul(steady, rise))
    trial = clip(choose(zero(inductance), steady, transient), neg(available), available)
    demand = mul(applied, trial)
    zeros = binary('fill', demand, 0.)
    positive = totals(pair('max', demand, zeros))
    negative = totals(pair('max', neg(demand), zeros))
    net = sub(positive, negative)
    forward = choose(gt(net, draw), divide(add(draw, negative), positive), 1.)
    reverse = choose(gt(neg(regen), net), divide(add(regen, positive), negative), 1.)
    scale = choose(gt(demand, zeros), motors_of(forward), choose(gt(zeros, demand), motors_of(reverse), 1.))
    actual = mul(trial, scale)
    force = mul(constant, actual)
    load = [total(mul(arm, force)) for arm in arms]
    loss = mul(resistance, mul(actual, actual))
    rate = divide(motor_dt, thermal)
    cooling = mul(conductance, rate)
    _, rise = response(cooling)
    gain = choose(zero(cooling), rate, divide(rise, conductance))
    temperature = add(start, mul(gain, sub(loss, mul(conductance, sub(start, ambient)))))
    power = mul(applied, actual)
    bus = totals(power)
    end = clip(sub(energy, mul(bus_dt, bus)), binary('fill', capacity, 0.), capacity)
    end = choose(mul(zero(gt(net, neg(full))), pair('eq', regen, full)), capacity, end)
    end = choose(mul(zero(gt(empty, net)), pair('eq', draw, empty)), binary('fill', end, 0.), end)
    outputs = [applied, force, *load, loss, power, bus]
    for field in (velocity, demand, positive, negative, actual, temperature, end, *outputs):
        reject(advancing, total(zero(finite(field))))
    failures = errors.pop(1)
    for error in errors.values():
        failures = add(failures, total(error))
    good = zero(failures)
    commit = mul(selected, expand(good, supplies))
    advance = motors_of(commit)

    def merge(state):
        return [choose(mask, new, old) for mask, new, old in
                zip((advance, advance, commit), state, previous, strict=True)]

    episodes = [choose(commit, new, old) for new, old in zip(episode, old_ep, strict=True)]
    frame = [choose(expand(good, field.shape[0]), field, 0.) for field in outputs]
    return pack([*merge(initial), *episodes, *merge((actual, temperature, end)), *frame, zero(good)])


def build(group, supplies, dofs, nenv, history_rows, G=1):
    motors = len(group)
    cx = _conv.Context(G)
    cx.fields['local'] = cx.temp(5 + 15 * supplies + 14 * motors + dofs * (motors + 1), 1)
    cx.fields['targets'] = cx.temp(4, nenv)
    cx.fields['history'] = cx.temp(4 + 5 * supplies + 2 * motors, max(history_rows, 1))
    output = emit(cx, group, supplies, dofs).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = 4

    @nki.jit
    def kernel(local, targets, history):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=local)
        nisa.dma_copy(dst=slots[1], src=targets)
        nisa.dma_copy(dst=slots[2], src=history)
        _execute(slots, ops)
        result = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return _conv.Kernel(BINDING.segment, tuple(cx.fields), ('result',), G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:3])


def _words(array):
    dtype = np.int64 if array.dtype.kind == 'i' else np.uint64
    digits = np.ascontiguousarray(array, dtype=dtype).view(np.uint16).reshape(*array.shape, 4)
    words = digits.astype(np.float32)
    if dtype == np.int64:
        words[..., 3] = digits[..., 3].view(np.int16)
    return words.transpose(0, 2, 1).reshape(len(array), 4 * array.shape[1])


def run(previous, episode, mode, actuator_moment, qvel, voltage, group, timestep, *,
        resistance, inductance, torque_constant, current_limit, ambient, heat_capacity,
        conductance, onset, cutoff, capacity, voltage_limit, drive_budget, regen_budget,
        point=None, history=None, G=1, launch=None):
    """Pack raw inputs only; launch receives a Kernel and the three physical input arrays."""
    moment, speed, command = map(np.asarray, (actuator_moment, qvel, voltage))
    nenv, motors, dofs = moment.shape
    rows, supplies = previous.state.energy.shape
    group = np.asarray(group)
    dt = np.asarray(timestep, np.float32)
    if rows != nenv or speed.shape != (nenv, dofs) or command.shape != (nenv, motors):
        raise ValueError('inconsistent batch shapes')
    if any(field.dtype != np.float32 for field in (moment, speed, command)):
        raise ValueError('expected float32 arrays')
    if group.shape != (motors,) or group.dtype.kind not in 'iu' or any(not 0 <= index < supplies for index in group):
        raise ValueError('invalid motor to supply mapping')
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive scalar timestep')
    mode, episode = (np.broadcast_to(value, (nenv, supplies)) for value in (mode, episode))
    if mode.dtype.kind not in 'iu' or episode.dtype.kind not in 'iu':
        raise ValueError('expected integer modes and episodes')
    history = previous if history is None else history
    count = len(history.env_id)
    for snapshot, size in ((previous, nenv), (history, count)):
        if (snapshot.env_id.shape != (size,) or snapshot.env_id.dtype.kind not in 'iu'
                or snapshot.episode.shape != (size, supplies) or snapshot.episode.dtype != episode.dtype):
            raise ValueError('invalid snapshot identity or episode')
    widths = (motors, motors, supplies)
    if point is None:
        point = DriveState(*(np.full((nenv, width), np.nan, np.float32) for width in widths))
    for state, size in ((previous.state, nenv), (history.state, count), (point, nenv)):
        for field, width in zip(state, widths, strict=True):
            if field.shape != (size, width) or field.dtype != np.float32:
                raise ValueError('inconsistent state shape or precision')
    motor_params = (resistance, inductance, torque_constant, current_limit, ambient, heat_capacity,
                    conductance, onset, cutoff)
    bus_params = capacity, voltage_limit, drive_budget, regen_budget
    params = [np.broadcast_to(value, (nenv, size)) for values, size in ((motor_params, motors), (bus_params, supplies))
              for value in values]
    if not nenv:
        initial, state = (DriveState(*(field.copy() for field in previous.state)) for _ in range(2))
        snapshot = DriveSnapshot(previous.env_id.copy(), previous.episode.copy(), state)
        frame = [np.empty((0, size), np.float32) for size in (motors, motors, dofs, motors, motors, supplies)]
        return JointInitResult(initial, snapshot, *frame, np.empty(0, bool))
    ids = _words(previous.env_id[:, None])
    local = np.concatenate((ids, _words(previous.episode), _words(episode), mode, *previous.state, *point,
                            moment.transpose(0, 2, 1).reshape(nenv, motors * dofs), speed, command,
                            np.broadcast_to(dt, (nenv, 1)), *params), axis=1, dtype=np.float32, casting='unsafe')
    table = np.concatenate((_words(history.env_id[:, None]), _words(history.episode), *history.state), axis=1)
    if not count:
        table = np.full((1, table.shape[1]), np.nan, np.float32)
    program = build(tuple(map(int, group)), supplies, dofs, nenv, count, G)
    targets, saved = (np.broadcast_to(data.T, shape).copy(order='C')
                      for data, shape in zip((ids, table), program.shapes[1:], strict=True))
    chunks = []
    batch = 128 * G
    for start in range(0, nenv, batch):
        indices = np.arange(start, start + batch)
        indices[indices >= nenv] = 0
        args = local[indices].reshape(program.shapes[0]), targets, saved
        result = program.simulate_batch(*args) if launch is None else launch(program, *args)
        chunks.append(result.reshape(batch, -1)[:nenv - start])
    output = np.concatenate(chunks)
    offset = 0

    def take(size):
        nonlocal offset
        offset += size
        return output[:, offset - size:offset].copy()

    initial = DriveState(*(take(size) for size in widths))
    words = take(4 * supplies).reshape(nenv, 4, supplies).transpose(0, 2, 1).astype(np.uint16, order='C')
    committed = words.view(np.uint64).reshape(nenv, supplies).astype(episode.dtype)
    state = DriveState(*(take(size) for size in widths))
    snapshot = DriveSnapshot(previous.env_id.copy(), committed, state)
    frame = [take(size) for size in (motors, motors, dofs, motors, motors, supplies)]
    return JointInitResult(initial, snapshot, *frame, take(1)[:, 0].astype(bool))
