"""Runtime supply identity, history claims and bidirectional motor settlement."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.actuation.drives.drive_dc_bus import kernel as dc
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

PowerGroupState = namedtuple('PowerGroupState', 'group_id energy bus_voltage current')
BusResult = namedtuple('BusResult', dc.BINDING.writes[:11])
PowerGroupResult = namedtuple('PowerGroupResult', 'state entry source_slot bus draw regen unmet rejected')
_SUPPLY = ('initial_energy', 'capacity', 'timestep', 'open_voltage', 'resistance', 'drive_budget', 'regen_budget')
_ENTRY = ('entry_energy', 'entry_voltage', 'entry_current')
_IDS = ('group_id', 'actuator_group', 'old_id')
BINDING = Binding('power_group_batch', (
    'actuator_moment', 'qvel', 'candidate_force', 'group_id', 'actuator_group', *_SUPPLY,
    'drive_efficiency', 'regen_efficiency', 'enabled', 'old_id', 'old_energy', 'old_voltage', 'old_current', 'reset'),
    (*BusResult._fields, *_ENTRY, 'source_slot', 'draw', 'regen', 'unmet', 'rejected', 'connected', 'group_id'))
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


@dataclass(frozen=True)
class GroupSpec:
    nu: int
    nv: int
    groups: int
    history: int
    _cache: dict = field(default_factory=dict, compare=False, repr=False, init=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def _ids(values, nenv, unique=True):
    value = np.asarray(values)
    if (value.ndim != 2 or len(value) != nenv or value.dtype.kind not in 'iu'
            or (value < -1).any() or (value > np.iinfo(np.int64).max).any()):
        raise ValueError('expected integer IDs per environment')
    if unique:
        for row in value:
            live = row[row >= 0]
            if np.unique(live).size != live.size:
                raise ValueError('duplicate group ID')
    return value.astype(np.int64)


def _pack(ids):
    """Three exact 21-bit limbs; the signed top limb preserves the -1 sentinel."""
    mask = (1 << 21) - 1
    return np.stack((ids & mask, (ids >> 21) & mask, ids >> 42), axis=-1).astype(np.int32)


def bind(actuator_moment, qvel, candidate_force, group_id, actuator_group, initial_energy, capacity,
         timestep, open_voltage, resistance, drive_budget, regen_budget, drive_efficiency=1,
         regen_efficiency=1, enabled=True, *, previous=None, reset=False):
    """Validate and pack ports. No slot assignment or history lookup on the host."""
    moment, speed, force = map(np.asarray, (actuator_moment, qvel, candidate_force))
    nenv, nu, nv = moment.shape
    if any(value.dtype != np.float32 for value in (moment, speed, force)):
        raise TypeError('expected float32 motor state')
    groups, owners = _ids(group_id, nenv), _ids(actuator_group, nenv, False)
    if not nenv or speed.shape != (nenv, nv) or force.shape != (nenv, nu) or owners.shape != force.shape:
        raise ValueError('inconsistent motor state shapes or empty batch')
    enabled, reset = np.broadcast_to(enabled, force.shape), np.broadcast_to(reset, (nenv,))
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('expected boolean enabled and reset')
    active = enabled & (owners >= 0)
    if not all(np.isfinite(value).all() for value in (speed, moment[active], force[active])):
        raise ValueError('nonfinite active state')
    params = [np.broadcast_to(np.asarray(value, np.float32), groups.shape) for value in
              (initial_energy, capacity, timestep, open_voltage, resistance, drive_budget, regen_budget)]
    live = groups >= 0
    if (not all((np.isfinite(value[live]) & (value[live] >= 0)).all() for value in params)
            or (params[0][live] > params[1][live]).any() or any((value[live] == 0).any() for value in params[2:4])):
        raise ValueError('invalid supply')
    efficiencies = [np.broadcast_to(np.asarray(value, np.float32), force.shape)
                    for value in (drive_efficiency, regen_efficiency)]
    if not all(((value > 0) & (value <= 1)).all() for value in efficiencies):
        raise ValueError('invalid efficiency')
    if previous is None:
        old = np.full_like(groups, -1)
        history = [np.zeros_like(params[0]) for _ in _ENTRY]
    else:
        old = _ids(previous.group_id, nenv)
        history = previous[1:]
        if any(value.shape != old.shape or value.dtype != np.float32 for value in history):
            raise ValueError('inconsistent history shape or precision')
    spec = GroupSpec(nu, nv, groups.shape[1], max(1, old.shape[1], groups.shape[1]))
    if not groups.shape[1]:
        groups = np.full((nenv, 1), -1, np.int64)
        params = [np.zeros(groups.shape, np.float32) for _ in _SUPPLY]
    if not nu or not nv:
        moment = np.pad(moment, ((0, 0), (0, int(not nu)), (0, int(not nv))))
        if not nv:
            speed = np.zeros((nenv, 1), np.float32)
        if not nu:
            force = np.zeros((nenv, 1), np.float32)
            owners = np.full(force.shape, -1, np.int64)
            enabled = np.zeros(force.shape, bool)
            efficiencies = [np.ones_like(force) for _ in efficiencies]
    if old.shape[1] < groups.shape[1]:
        padding = ((0, 0), (0, groups.shape[1] - old.shape[1]))
        old = np.pad(old, padding, constant_values=-1)
        history = [np.pad(value, padding) for value in history]
    outputs = [np.empty_like(value) for value in (force, force, speed, force, force)]
    outputs.extend(np.empty(groups.shape, np.int64 if name == 'source_slot' else np.float32)
                   for name in BINDING.writes[5:-2])
    return spec, _Data(nenv, np.float32, moment, speed, force, _pack(groups), _pack(owners), *params,
                        *efficiencies, enabled, _pack(old), *history, reset, *outputs, np.empty_like(enabled))


def _match(cx, groups, identity, live):
    op = cx.binary
    other = op('mul_rows', op('fill', groups, 1.), identity)
    distance = dc._sum(cx, op('abs', op('sub', groups, other)))
    return op('mul', live, op('le', distance, 0.))


def _claim(cx, model, groups, live):
    fields, op = cx.fields, cx.binary
    for name in _SUPPLY:
        fields[name] = cx.select(live, fields[name], 1. if name in ('timestep', 'open_voltage') else 0.)
    fields['entry_energy'] = op('copy', fields['initial_energy'])
    fields['entry_voltage'] = cx.select(live, fields['open_voltage'], 0.)
    fields['entry_current'] = op('fill', live, 0.)
    source = op('fill', live, -1.)
    inherit = op('mul_rows', live, op('le', op('copy', fields['reset']), 0.))
    old = op('copy', fields['old_id'])
    ones = op('fill', live, 1.)
    for slot in range(model.history):
        mark = dc._live(cx)
        match = _match(cx, groups, old.rows(slot, 1), inherit)
        cx.issue('copy_if', source, op('fill', live, float(slot)), match)
        for dest, name in zip(_ENTRY, ('old_energy', 'old_voltage', 'old_current'), strict=True):
            value = op('mul_rows', ones, fields[name].rows(slot, 1))
            cx.issue('copy_if', fields[dest], value, match)
        dc._release_since(cx, mark)
    fields['source_slot'] = cx.temp(model.groups, 1, nl.int32)
    cx.issue('copy', fields['source_slot'], source)
    fields['energy'] = fields['entry_energy']


def _allocate(cx, demand, net):
    """Freeze small requests and split the remaining budget among pending motors."""
    op = cx.binary
    width = demand.shape[1]
    target = dc._circuit(cx, net)
    direction = op('sub', op('greater', net, target), op('greater', target, net))
    directed = op('mul', demand, dc._expand(cx, direction, width))
    remaining = op('add', op('abs', target), dc._sum(cx, dc._positive(cx, op('neg', directed))))
    pending = op('greater', directed, op('fill', directed, 0.))
    for index in range(width):
        mark = dc._live(cx)
        count = dc._sum(cx, pending)
        divisor = cx.select(op('ge', count, 1.), count, 1.)
        share = dc._expand(cx, op('mul', remaining, emit_recip(cx, divisor)), width)
        large = op('greater', directed, share)
        if index + 1 < width:
            small = op('sub', pending, op('mul', pending, large))
            cx.issue('sub', remaining, remaining, dc._sum(cx, op('mul', small, directed)))
        cx.issue('mul', pending, pending, large)
        dc._release_since(cx, mark, share)
        if index + 1 < width:
            cx.release(share)
    return pending, share


def emit(cx, model, constants=()):
    """Match runtime identities and settle all groups in a single resident context."""
    resident = dc._live(cx)
    fields, op = cx.fields, cx.binary
    groups = op('copy', fields['group_id'])
    live = op('ge', groups.cols(2), 0.)
    _claim(cx, model, groups, live)
    owners = op('copy', fields['actuator_group'])
    members = cx.temp(model.groups, model.nu)
    for motor in range(model.nu):
        mark = dc._live(cx)
        cx.issue('copy', members.cols(motor), _match(cx, groups, owners.rows(motor, 1), live))
        dc._release_since(cx, mark)
    active = op('fill', fields['candidate_force'], 0.)
    for group in range(model.groups):
        cx.issue('add', active, active, members.rows(group, 1))
    fields['connected'] = cx.temp(1, model.nu, nl.int32)
    cx.issue('copy', fields['connected'], active)
    active = cx.select(fields['enabled'], active, 0.)
    force = cx.select(active, fields['candidate_force'], 0.)
    moment = cx.temp(model.nu, model.nv)
    for motor in range(model.nu):
        mark = dc._live(cx)
        mask = dc._expand(cx, active.cols(motor), model.nv)
        cx.issue('copy', moment.rows(motor, 1), cx.select(mask, fields['actuator_moment'].rows(motor, 1), 0.))
        dc._release_since(cx, mark)
    speeds = dc._sum(cx, op('mul_rows', moment, fields['qvel']))
    velocity = cx.temp(1, model.nu)
    for motor in range(model.nu):
        cx.issue('copy', velocity.cols(motor), speeds.rows(motor, 1))
    drive, regen = fields['drive_efficiency'], fields['regen_efficiency']

    def electrical(shaft):
        return cx.select(op('ge', shaft, 0.), dc._divide(cx, shaft, drive), op('mul', shaft, regen))

    request = electrical(op('mul', velocity, force))
    demand = op('mul_rows', members, request)
    net = dc._sum(cx, demand)
    pending, share = _allocate(cx, demand, net)
    limited, award = op('fill', force, 0.), op('fill', force, 0.)
    for group in range(model.groups):
        mask = pending.rows(group, 1)
        cx.issue('add', limited, limited, mask)
        cx.issue('copy_if', award, share.rows(group, 1), mask)
    applied = cx.select(op('ge', request, 0.), op('mul', award, drive), op('neg', dc._divide(cx, award, regen)))
    cx.issue('copy_if', force, dc._divide(cx, applied, cx.select(limited, velocity, 1.)), limited)
    load = op('fill', fields['qvel'], 0.)
    for motor in range(model.nu):
        mark = dc._live(cx)
        term = op('mul', moment.rows(motor, 1), dc._expand(cx, force.cols(motor), model.nv))
        cx.issue('add', load, load, term)
        dc._release_since(cx, mark)
    shaft = op('mul', velocity, force)
    accepted = electrical(shaft)
    fields.update(actuator_velocity=velocity, actuator_force=force, qfrc_actuator=load, shaft_power=shaft,
                  electrical_power=accepted, bus_voltage=cx.select(live, fields['bus_voltage'], 0.))
    dt = fields['timestep']
    excess = op('mul', dt, op('sub', net, fields['bus_power']))
    for name, power in (('draw', accepted), ('regen', op('neg', accepted))):
        fields[name] = op('mul', dt, dc._sum(cx, op('mul_rows', members, dc._positive(cx, power))))
    fields['unmet'] = dc._positive(cx, excess)
    fields['rejected'] = dc._positive(cx, op('neg', excess))
    dc._release_since(cx, resident, *fields.values())


def build(m, G=1):
    if min(m.nu, m.nv, m.groups) < 0 or m.history < 1:
        raise ValueError('invalid tile sizes')
    m = GroupSpec(max(m.nu, 1), max(m.nv, 1), max(m.groups, 1), m.history)
    cx = _conv.Context(G)
    inputs = ((m.nu, m.nv), (1, m.nv), (1, m.nu), (m.groups, 3), (m.nu, 3), *((m.groups, 1),) * 7,
              *((1, m.nu),) * 3, (m.history, 3), *((m.history, 1),) * 3, (1, 1))
    types = tuple(np.int32 if name in (*_IDS, 'enabled', 'reset') else np.float32 for name in BINDING.reads)
    for name, shape, dtype in zip(BINDING.reads, inputs, types, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
    emit(cx, m)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(actuator_moment, qvel, candidate_force, group_id, actuator_group, initial_energy, capacity,
               timestep, open_voltage, resistance, drive_budget, regen_budget, drive_efficiency, regen_efficiency,
               enabled, old_id, old_energy, old_voltage, old_current, reset):
        args = (actuator_moment, qvel, candidate_force, group_id, actuator_group, initial_energy, capacity,
                timestep, open_voltage, resistance, drive_budget, regen_budget, drive_efficiency, regen_efficiency,
                enabled, old_id, old_energy, old_voltage, old_current, reset)
        tiles = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate(args):
            nisa.dma_copy(dst=tiles[index], src=value)
        _conv.execute_ops(tiles, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)


def unpack(spec, data):
    """Restore the logical port widths after physical tail and empty-axis padding."""
    if not np.array_equal(data.connected, data.actuator_group[..., 2] >= 0):
        raise ValueError('unknown actuator group ID')
    low, middle, high = np.moveaxis(data.group_id[:, :spec.groups].astype(np.int64), -1, 0)
    groups = low | (middle << 21) | (high << 42)
    widths = (spec.nu, spec.nu, spec.nv, spec.nu, spec.nu, *(spec.groups,) * 6)
    bus = BusResult(*(getattr(data, name)[:, :width] for name, width in zip(BusResult._fields, widths, strict=True)))
    state = PowerGroupState(groups.copy(), bus.energy, bus.bus_voltage, bus.current)
    entry = PowerGroupState(groups, *(getattr(data, name)[:, :spec.groups] for name in _ENTRY))
    if not ((entry.energy >= 0) & (entry.energy <= data.capacity[:, :spec.groups]) | (groups < 0)).all():
        raise ValueError('inherited energy outside capacity')
    accounts = (data.draw, data.regen, data.unmet, data.rejected)
    return PowerGroupResult(state, entry, data.source_slot[:, :spec.groups], bus,
                            *(value[:, :spec.groups] for value in accounts))


def run(*args, **kwargs):
    spec, data = bind(*args, **kwargs)
    result, _ = _conv.run_segment(spec, data, BINDING.segment)
    return unpack(spec, result)
