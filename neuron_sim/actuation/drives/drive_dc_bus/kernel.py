"""Standalone float32 DC bus step with runtime motor membership."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div_rounded
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    'drive_dc_bus',
    ('actuator_moment', 'qvel', 'candidate_force', 'group_slots', 'energy', 'capacity', 'timestep',
     'open_voltage', 'resistance', 'drive_budget', 'regen_budget', 'drive_efficiency', 'regen_efficiency', 'enabled'),
    ('actuator_velocity', 'actuator_force', 'qfrc_actuator', 'shaft_power', 'electrical_power', 'bus_power',
     'bus_voltage', 'current', 'loss', 'storage_power', 'energy', 'active', 'limited'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


class BusSpec(NamedTuple):
    nu: int
    nv: int
    groups: int
    slots: int


def bind(actuator_moment, qvel, candidate_force, group_slots, energy, capacity, timestep,
         open_voltage, resistance, drive_budget, regen_budget, drive_efficiency=1, regen_efficiency=1,
         enabled=True):
    """Pack validated inputs of the reference's domain; no allocation decisions are made here."""
    moment, speed, force, initial = map(np.asarray, (actuator_moment, qvel, candidate_force, energy))
    if any(value.dtype != np.float32 for value in (moment, speed, force, initial)):
        raise TypeError('expected float32 state')
    nenv, nu, nv = moment.shape
    slots = np.asarray(group_slots)
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or np.any(slots < -1) or np.any(slots >= nu):
        raise ValueError('invalid group slots')
    members = slots[slots >= 0]
    if np.unique(members).size != members.size:
        raise ValueError('duplicate actuator')
    if speed.shape != (nenv, nv) or force.shape != (nenv, nu) or initial.shape != (nenv, len(slots)):
        raise ValueError('inconsistent state shapes')
    enabled = np.broadcast_to(enabled, force.shape)
    if enabled.dtype != np.bool_:
        raise TypeError('expected boolean enabled')
    params = [np.broadcast_to(np.asarray(value, np.float32), initial.shape) for value in
              (capacity, timestep, open_voltage, resistance, drive_budget, regen_budget)]
    efficiencies = [np.broadcast_to(np.asarray(value, np.float32), force.shape) for value in
                    (drive_efficiency, regen_efficiency)]
    if (not all(np.all(np.isfinite(value) & (value >= 0)) for value in params)
            or np.any(params[1] == 0) or np.any(params[2] == 0)
            or not np.all((initial >= 0) & (initial <= params[0]))
            or not all(np.all((value > 0) & (value <= 1)) for value in efficiencies)):
        raise ValueError('invalid supply or efficiency')
    return _Data(nenv, np.float32, moment, speed, force, np.broadcast_to(slots, (nenv, *slots.shape)), initial,
                 *params, *efficiencies, enabled, np.empty_like(force), np.empty_like(force), np.empty_like(speed),
                 np.empty_like(force), np.empty_like(force), *(np.empty_like(initial) for _ in range(5)),
                 np.empty_like(enabled), np.empty_like(enabled))


def _live(cx):
    return set(range(len(cx.shapes))) - cx.free


def _release_since(cx, mark, *keep):
    for slot in _live(cx) - mark - {tile.slot for tile in keep}:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _sum(cx, tile):
    result = cx.temp(tile.shape[0], 1)
    cx.issue('sum_cols', result, tile)
    return result


def _expand(cx, column, width):
    result = cx.temp(column.shape[0], width)
    for index in range(width):
        cx.issue('copy', result.cols(index), column)
    return result


def _minimum(cx, left, right):
    return cx.select(cx.binary('greater', left, right), right, left)


def _positive(cx, value):
    return cx.select(cx.binary('ge', value, 0.), value, 0.)


def _divide(cx, value, divisor):
    result = emit_div_rounded(cx, value, divisor)
    unit = cx.binary('le', cx.binary('abs', cx.binary('offset', divisor, -1.)), 0.)
    cx.issue('copy_if', result, value, unit)
    return result


def _circuit(cx, net):
    mark = _live(cx)
    fields, op = cx.fields, cx.binary
    source, ohms, dt = fields['open_voltage'], fields['resistance'], fields['timestep']
    energy, capacity = fields['energy'], fields['capacity']
    available = _divide(cx, _divide(cx, energy, dt), source)
    charge = _divide(cx, _divide(cx, op('sub', capacity, energy), dt), source)
    resistive = op('greater', ohms, op('fill', ohms, 0.))
    peak = _divide(cx, op('scale', source, .5), cx.select(resistive, ohms, 1.))
    past_peak = op('mul', resistive, op('greater', available, peak))
    discharge = cx.select(past_peak, peak, available)
    endpoint = op('sub', source, op('mul', ohms, discharge))
    upper = op('mul', discharge, endpoint)
    lower = op('mul', charge, op('add', source, op('mul', ohms, charge)))
    draw = _minimum(cx, fields['drive_budget'], upper)
    regen = _minimum(cx, fields['regen_budget'], lower)
    power = op('neg', _minimum(cx, regen, op('neg', _minimum(cx, draw, net))))
    at_upper = op('le', op('sub', upper, power), 0.)
    at_lower = op('le', op('add', lower, power), 0.)
    disc = _positive(cx, op('sub', op('mul', source, source), op('mul', op('scale', ohms, 4.), power)))
    root = op('mul', disc, emit_rsqrt(cx, cx.select(op('greater', disc, op('fill', disc, 0.)), disc, 1.)))
    voltage = cx.select(at_upper, endpoint, op('scale', op('add', source, root), .5))
    cx.issue('copy_if', voltage, source, op('le', op('abs', power), 0.))
    cx.issue('copy_if', voltage, source, op('le', ohms, 0.))
    current = emit_div_rounded(cx, power, voltage)
    storage = op('mul', source, current)
    updated = _minimum(cx, capacity, _positive(cx, op('sub', energy, op('mul', dt, storage))))
    exhausted = op('mul', at_upper, op('le', past_peak, 0.))
    updated = cx.select(at_lower, capacity, cx.select(exhausted, op('fill', energy, 0.), updated))
    fields.update(bus_power=power, bus_voltage=voltage, current=current, storage_power=storage,
                  loss=op('mul', ohms, op('mul', current, current)), energy=updated)
    _release_since(cx, mark, *fields.values())
    return power


def _allocate(cx, demand, rounds):
    op = cx.binary
    width = demand.shape[1]
    net = _sum(cx, demand)
    target = _circuit(cx, net)
    direction = op('sub', op('greater', net, target), op('greater', target, net))
    directed = op('mul', demand, _expand(cx, direction, width))
    remaining = op('add', op('abs', target), _sum(cx, _positive(cx, op('neg', directed))))
    pending = op('greater', directed, op('fill', directed, 0.))
    for index in range(rounds):
        mark = _live(cx)
        count = _sum(cx, pending)
        divisor = cx.select(op('ge', count, 1.), count, 1.)
        share = _expand(cx, _divide(cx, remaining, divisor), width)
        large = op('greater', directed, share)
        if index + 1 < rounds:
            small = op('sub', pending, op('mul', pending, large))
            cx.issue('sub', remaining, remaining, _sum(cx, op('mul', small, directed)))
        cx.issue('mul', pending, pending, large)
        _release_since(cx, mark, share)
        if index + 1 < rounds:
            cx.release(share)
    return pending, share


def emit(cx, model, constants=()):
    """Emit one step into a resident Context; replace energy with its successor."""
    resident = _live(cx)
    fields, op = cx.fields, cx.binary
    nu, nv, groups, rounds = model
    slots = op('copy', fields['group_slots'])
    membership = cx.temp(groups, nu)
    for motor in range(nu):
        mark = _live(cx)
        match = op('mul', op('ge', slots, float(motor)), op('le', slots, float(motor)))
        cx.issue('copy', membership.cols(motor), _sum(cx, match))
        _release_since(cx, mark)
    active = op('fill', fields['candidate_force'], 0.)
    for group in range(groups):
        cx.issue('add', active, active, membership.rows(group, 1))
    active = cx.select(fields['enabled'], active, 0.)
    force = cx.select(active, fields['candidate_force'], 0.)
    moment = cx.temp(nu, nv)
    for motor in range(nu):
        mark = _live(cx)
        mask = _expand(cx, active.cols(motor), nv)
        cx.issue('copy', moment.rows(motor, 1), cx.select(mask, fields['actuator_moment'].rows(motor, 1), 0.))
        _release_since(cx, mark)
    speeds = _sum(cx, op('mul_rows', moment, fields['qvel']))
    velocity = cx.temp(1, nu)
    for motor in range(nu):
        cx.issue('copy', velocity.cols(motor), speeds.rows(motor, 1))
    drive, regen = fields['drive_efficiency'], fields['regen_efficiency']

    def electrical(shaft):
        return cx.select(op('ge', shaft, 0.), _divide(cx, shaft, drive), op('mul', shaft, regen))

    request = electrical(op('mul', velocity, force))
    pending, share = _allocate(cx, op('mul_rows', membership, request), rounds)
    limited = op('fill', force, 0.)
    award = op('fill', force, 0.)
    for group in range(groups):
        mask = pending.rows(group, 1)
        cx.issue('add', limited, limited, mask)
        cx.issue('copy_if', award, share.rows(group, 1), mask)
    applied = cx.select(op('ge', request, 0.), op('mul', award, drive), op('neg', _divide(cx, award, regen)))
    reduced = _divide(cx, applied, cx.select(limited, velocity, 1.))
    cx.issue('copy_if', force, reduced, limited)
    shaft = op('mul', velocity, force)
    load = op('fill', fields['qvel'], 0.)
    for motor in range(nu):
        mark = _live(cx)
        term = op('mul', moment.rows(motor, 1), _expand(cx, force.cols(motor), nv))
        cx.issue('add', load, load, term)
        _release_since(cx, mark)
    fields.update(actuator_velocity=velocity, actuator_force=force, qfrc_actuator=load, shaft_power=shaft,
                  electrical_power=electrical(shaft))
    for name, value in (('active', active), ('limited', limited)):
        fields[name] = cx.temp(1, nu, nl.int32)
        cx.issue('copy', fields[name], value)
    _release_since(cx, resident, *fields.values())


def build(m, G=1):
    nu, nv, groups, slots = m
    if any(type(size) is not int or size < 1 for size in m):
        raise ValueError('expected positive static dimensions')
    cx = _conv.Context(G)
    inputs = ((nu, nv), (1, nv), (1, nu), (groups, slots), *((groups, 1),) * 7, *((1, nu),) * 3)
    for name, shape in zip(BINDING.reads, inputs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('group_slots', 'enabled') else nl.float32)
    emit(cx, m)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(moment, speed, force, table, energy, capacity, dt, source, ohms, drive, regen, motor, gen, enabled):
        tiles = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (moment, speed, force, table, energy, capacity, dt, source, ohms, drive, regen, motor, gen, enabled)
        for index, value in enumerate(args):
            nisa.dma_copy(dst=tiles[index], src=value)
        _conv.execute_ops(tiles, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            results.append(out)
        return tuple(results)

    types = tuple(np.int32 if name in ('group_slots', 'enabled') else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def run(*args, **kwargs):
    data = bind(*args, **kwargs)
    spec = BusSpec(*data.actuator_moment.shape[1:], *data.group_slots.shape[1:])
    return build(spec).simulate(data)
