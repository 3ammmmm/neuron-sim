"""Standalone NKI step for time-weighted shared drive limits."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div_rounded
from neuron_sim.types import Binding

WindowState = namedtuple('WindowState', 'duration drive regen cursor')
PowerResult = namedtuple('PowerResult', 'actuator_velocity actuator_force qfrc_actuator shaft_power '
                         'drive_used regen_used drive_limited regen_limited limited')
WindowResult = namedtuple('WindowResult', 'state available_energy drive_budget power drive_energy '
                          'regen_energy step_regen_energy')
BINDING = Binding('drive_power_window',
                  ('actuator_moment', 'qvel', 'candidate_force', 'old_duration', 'old_drive', 'old_regen',
                   'old_cursor', 'dt', 'window', 'energy_limit', 'regen_budget', 'enabled', 'reset'),
                  (*WindowState._fields, 'available_energy', 'drive_budget', *PowerResult._fields,
                   'drive_energy', 'regen_energy', 'step_regen_energy', 'overflow'))


def _minimum(cx, left, right):
    larger = cx.binary('greater', left, right)
    result = cx.select(larger, right, left)
    cx.release(larger)
    return result


def _clip(cx, capacity):
    fields = cx.fields
    span = _minimum(cx, fields['dt'], fields['window'])
    write = cx.binary('copy', fields['old_cursor'])
    remaining = cx.binary('sub', fields['window'], span)
    zero = cx.binary('fill', span, 0.)
    for tile in (write, remaining):
        cx.issue('copy_if', tile, zero, fields['reset'])
    kept = fields['duration']
    cx.issue('fill', kept, kept, 0.)
    for wrapped in (False, True):
        for index in reversed(range(capacity)):
            active = cx.binary('le' if wrapped else 'ge', write, float(index if wrapped else index + 1))
            overlap = _minimum(cx, fields['old_duration'].cols(index), remaining)
            cx.issue('mul', overlap, overlap, active)
            cx.issue('add', kept.cols(index), kept.cols(index), overlap)
            cx.issue('sub', remaining, remaining, overlap)
            cx.release(active)
            cx.release(overlap)
    cx.release(remaining)
    empty = cx.binary('fill', kept, 0.)
    alive = cx.binary('greater', kept, empty)
    cx.release(empty)
    for name in ('drive', 'regen'):
        cx.issue('fill', fields[name], fields[name], 0.)
        cx.issue('copy_if', fields[name], fields['old_' + name], alive)
    cx.release(alive)
    work = cx.binary('mul', kept, fields['drive'])
    past = fields['available_energy']
    cx.issue('sum_cols', past, work)
    cx.release(work)
    credit = cx.binary('sub', fields['energy_limit'], past)
    positive = cx.binary('greater', credit, zero)
    cx.issue('copy', past, zero)
    cx.issue('copy_if', past, credit, positive)
    cx.release(credit)
    cx.release(positive)
    budget = emit_div_rounded(cx, past, span)
    cx.issue('copy', fields['drive_budget'], budget)
    cx.release(budget)
    cx.release(zero)
    return write, span


def _allocate(cx, slots, nv):
    fields = cx.fields
    velocity, force = fields['actuator_velocity'], fields['actuator_force']
    shaft, load = fields['shaft_power'], fields['qfrc_actuator']
    moment = cx.binary('fill', fields['actuator_moment'], 0.)
    flags = cx.binary('fill', force, 0.)
    for tile in (velocity, force, load):
        cx.issue('fill', tile, tile, 0.)
    for column in range(nv):
        cx.issue('copy_if', moment.cols(column), fields['actuator_moment'].cols(column), fields['enabled'])
    products = cx.binary('mul_rows', moment, fields['qvel'])
    speed = cx.temp(moment.shape[0], 1)
    cx.issue('sum_cols', speed, products)
    cx.release(products)
    for row in slots:
        for member in row:
            enabled = fields['enabled'].rows(member, 1)
            cx.issue('copy_if', velocity.rows(member, 1), speed.rows(member, 1), enabled)
            cx.issue('copy_if', force.rows(member, 1), fields['candidate_force'].rows(member, 1), enabled)
    cx.release(speed)
    cx.issue('mul', shaft, velocity, force)
    zero = cx.temp(1, 1)
    cx.issue('fill', zero, zero, 0.)
    for group, row in enumerate(slots):
        for direction in ('drive', 'regen'):
            total = cx.binary('copy', zero)
            demands = []
            for member in row:
                value = shaft.rows(member, 1)
                signed = cx.binary('neg' if direction == 'regen' else 'copy', value)
                positive = cx.binary('greater', signed, zero)
                demands.append(positive)
                cx.issue('mul', signed, signed, positive)
                cx.issue('add', total, total, signed)
                cx.release(signed)
            budget = fields[direction + '_budget'].rows(group, 1)
            excess = cx.binary('greater', total, budget)
            cx.issue('copy', fields[direction + '_limited'].rows(group, 1), excess)
            safe = cx.select(excess, total, 1.)
            scale = emit_div_rounded(cx, budget, safe)
            cx.release(safe)
            cx.release(total)
            used = fields[direction + '_used'].rows(group, 1)
            cx.issue('copy', used, zero)
            for member, positive in zip(row, demands, strict=True):
                channel = force.rows(member, 1)
                limited = flags.rows(member, 1)
                affected = cx.binary('mul', positive, excess)
                cx.issue('copy_if', limited, affected, affected)
                factor = cx.select(affected, scale, 1.)
                cx.issue('mul', channel, channel, factor)
                actual = cx.binary('mul', channel, velocity.rows(member, 1))
                cx.issue('abs', actual, actual)
                cx.issue('mul', actual, actual, positive)
                cx.issue('add', used, used, actual)
                for tile in (positive, affected, factor, actual):
                    cx.release(tile)
            cx.release(excess)
            cx.release(scale)
    cx.release(zero)
    cx.issue('copy', fields['limited'], flags)
    cx.release(flags)
    cx.issue('mul', shaft, velocity, force)
    for column in range(nv):
        terms = cx.binary('mul', moment.cols(column), force)
        for row in slots:
            for member in row:
                cx.issue('add', load.cols(column), load.cols(column), terms.rows(member, 1))
        cx.release(terms)
    cx.release(moment)


def emit(cx, model, constants=()):
    """Clip newest first, allocate by direction, then commit exactly one interval."""
    nv, slots, capacity = model
    fields = cx.fields
    write, span = _clip(cx, capacity)
    _allocate(cx, slots, nv)
    overflow = cx.binary('fill', span, 0.)
    for index in range(capacity):
        target = cx.binary('ge', write, float(index))
        upper = cx.binary('lt', write, float(index + 1))
        cx.issue('mul', target, target, upper)
        cx.release(upper)
        cx.issue('copy_if', overflow, fields['duration'].cols(index), target)
        for name, value in (('duration', span), ('drive', fields['drive_used']), ('regen', fields['regen_used'])):
            cx.issue('copy_if', fields[name].cols(index), value, target)
        cx.release(target)
    cx.issue('fill', span, span, 0.)
    cx.issue('greater', overflow, overflow, span)
    cx.issue('copy', fields['overflow'], overflow)
    cx.release(overflow)
    cx.release(span)
    cx.issue('offset', write, write, 1.)
    inside = cx.binary('lt', write, float(capacity))
    cx.issue('mul', write, write, inside)
    cx.issue('copy', fields['cursor'], write)
    cx.release(inside)
    cx.release(write)
    for name in ('drive', 'regen'):
        work = cx.binary('mul', fields['duration'], fields[name])
        cx.issue('sum_cols', fields[name + '_energy'], work)
        cx.release(work)
    cx.issue('mul', fields['step_regen_energy'], fields['dt'], fields['regen_used'])


def build(m, G=1):
    """Specialize on (nu, nv, group_slots, capacity), not clocks or enable bits."""
    nu, nv, group_slots, capacity = m
    indices = np.asarray(group_slots)
    if indices.ndim != 2 or indices.dtype.kind not in 'iu' or (indices < -1).any() or (indices >= nu).any():
        raise ValueError('invalid group slots')
    members = indices[indices >= 0]
    if len(np.unique(members)) != members.size:
        raise ValueError('duplicate actuator')
    slots = tuple(tuple(map(int, row[row >= 0])) for row in indices)
    groups = len(slots)
    cx = _conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        base = name.removeprefix('old_')
        rows, width = groups, 1
        if base in ('duration', 'drive', 'regen'):
            width = capacity
        elif name == 'actuator_moment':
            rows, width = nu, nv
        elif name in ('qvel', 'qfrc_actuator'):
            rows, width = 1, nv
        elif name in ('candidate_force', 'enabled', 'actuator_velocity', 'actuator_force', 'shaft_power', 'limited'):
            rows = nu
        integer = base in ('cursor', 'enabled', 'reset', 'limited', 'drive_limited', 'regen_limited', 'overflow')
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    emit(cx, (nv, slots, capacity))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def step(moment, qvel, force, duration, drive, regen, cursor, dt, window, limit, budget, enabled, reset):
        inputs = (moment, qvel, force, duration, drive, regen, cursor, dt, window, limit, budget, enabled, reset)
        tiles = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=field)
        _conv.execute_ops(tiles, ops)
        result = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=tiles[index])
            result.append(dest)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        step, shapes[:count], tuple(np.int32 if dtype == nl.int32 else np.float32
                                                   for dtype in dtypes[:count]))


def run(actuator_moment, qvel, candidate_force, group_slots, state, dt, window, energy_limit,
        *, regen_budget=np.inf, enabled=True, reset=False, G=1):
    """Pack standalone fields and simulate each physical batch."""
    nenv, nu, nv = actuator_moment.shape
    shape = (nenv, len(group_slots))
    duration, drive, regen, cursor = state
    if qvel.shape != (nenv, nv) or candidate_force.shape != (nenv, nu):
        raise ValueError('inconsistent channel shapes')
    if any(value.dtype != np.float32 for value in (actuator_moment, qvel, candidate_force, duration, drive, regen)):
        raise TypeError('expected float32')
    if duration.ndim != 3 or duration.shape[:2] != shape or not duration.shape[2] or not (
            drive.shape == regen.shape == duration.shape):
        raise ValueError('invalid history')
    capacity = duration.shape[2]
    if cursor.shape != shape or cursor.dtype.kind not in 'iu' or (cursor < 0).any() or (cursor >= capacity).any():
        raise ValueError('invalid cursor')
    dt, window, limit, budget = (np.broadcast_to(np.asarray(value, np.float32), shape)
                                 for value in (dt, window, energy_limit, regen_budget))
    valid = (dt > 0) & np.isfinite(dt) & (window > 0) & np.isfinite(window) & (limit >= 0) & (budget >= 0)
    if not valid.all():
        raise ValueError('invalid clock or limit')
    enabled, reset = np.broadcast_to(enabled, candidate_force.shape), np.broadcast_to(reset, shape)
    if enabled.dtype != bool or reset.dtype != bool:
        raise ValueError('expected boolean masks')
    kernel = build((nu, nv, group_slots, capacity), G)
    values = (actuator_moment, qvel, candidate_force, *state, dt, window, limit, budget, enabled, reset)
    data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, values, strict=True)))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    outputs = dict(zip(kernel.writes, zip(*batches, strict=True), strict=True)) if batches else {}

    def unpack(name):
        target = shape
        if name in ('duration', 'drive', 'regen'):
            target = duration.shape
        elif name in ('actuator_velocity', 'actuator_force', 'shaft_power', 'limited'):
            target = candidate_force.shape
        elif name == 'qfrc_actuator':
            target = qvel.shape
        dtype = np.float32
        if name == 'cursor':
            dtype = int
        elif name in ('drive_limited', 'regen_limited', 'limited', 'overflow'):
            dtype = bool
        if not batches:
            return np.empty(target, dtype)
        values = np.concatenate(outputs[name]).reshape(-1, *target[1:])[:nenv]
        return values.astype(dtype, copy=False)

    if unpack('overflow').any():
        raise ValueError('capacity too small for live window intervals')
    history = WindowState(*map(unpack, WindowState._fields))
    power = PowerResult(*map(unpack, PowerResult._fields))
    return WindowResult(history, unpack('available_energy'), unpack('drive_budget'), power,
                        unpack('drive_energy'), unpack('regen_energy'), unpack('step_regen_energy'))
