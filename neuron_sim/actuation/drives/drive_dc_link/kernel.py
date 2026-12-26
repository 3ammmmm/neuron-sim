"""Standalone DC link step with runtime per-environment branch routing."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding(
    'drive_dc_link',
    ('voltage', 'capacitance', 'voltage_limit', 'group_id', 'supply_current', 'drive_current',
     'regen_current', 'timestep', 'connected'),
    ('supply_current', 'drive_current', 'regen_current', 'capacitor_current', 'shunt_current',
     'charge', 'voltage', 'energy', 'energy_change', 'supply_work', 'drive_work', 'regen_work', 'shunt_work'),
)
DCLinkResult = namedtuple('DCLinkResult', BINDING.writes)


def _release(cx, *tiles):
    for tile in tiles:
        cx.release(tile)


def _exact(cx, source):
    return cx.binary('recip_exact', source)


def _route(cx, ids, connected, channels, groups):
    index = cx.binary('copy', ids)
    active = cx.binary('ge', index, 0)
    valid = cx.binary('lt', index, groups)
    cx.issue('mul', active, active, valid)
    cx.issue('mul', active, active, connected)
    clean = tuple(cx.select(active, channel, 0.) for channel in channels)
    _release(cx, active, valid)
    supply, drive, regen = clean
    injected = cx.binary('add', supply, regen)
    incoming, demand = cx.temp(groups, 1), cx.temp(groups, 1)
    masks = []
    for group in range(groups):
        mask = cx.binary('ge', index, group)
        upper = cx.binary('lt', index, group + 1)
        cx.issue('mul', mask, mask, upper)
        cx.release(upper)
        masks.append(mask)
        for source, total in ((injected, incoming), (drive, demand)):
            terms = cx.binary('mul', source, mask)
            target = total.rows(group, 1)
            cx.issue('copy', target, terms.rows(0, 1))
            for branch in range(1, ids.shape[0]):
                cx.issue('add', target, target, terms.rows(branch, 1))
            cx.release(terms)
    _release(cx, index, injected)
    return clean, incoming, demand, masks


def _advance(cx, voltage, cap, limit, dt, incoming, demand):
    inverse_dt = emit_recip(cx, dt, seed=_exact, steps=0)
    discharge = cx.binary('mul', cap, voltage)
    room = cx.binary('sub', limit, voltage)
    cx.issue('mul', room, cap, room)
    for bound in (discharge, room):
        cx.issue('mul_rows', bound, bound, inverse_dt)
    cx.release(inverse_dt)
    net = cx.binary('sub', incoming, demand)
    available = cx.binary('add', incoming, discharge)
    cx.issue('scale', discharge, discharge, -1.)
    shortage = cx.binary('greater', discharge, net)
    inverse = emit_recip_or(cx, demand, shortage, 0., seed=_exact, steps=0)
    cx.issue('mul', available, available, inverse)
    scale = cx.select(shortage, available, 1.)
    _release(cx, available, inverse, shortage)

    above_floor = cx.binary('greater', net, discharge)
    below_limit = cx.binary('greater', room, net)
    shunt = cx.binary('sub', net, room)
    negative = cx.binary('lt', shunt, 0.)
    zero = cx.binary('fill', net, 0.)
    cx.issue('copy_if', shunt, zero, negative)
    lower_clipped = cx.select(above_floor, net, discharge)
    current = cx.select(below_limit, lower_clipped, room)
    _release(cx, net, discharge, room, lower_clipped, negative)
    delta = cx.binary('mul_rows', current, dt)
    inverse = emit_recip(cx, cap, seed=_exact, steps=0)
    end = cx.binary('mul', delta, inverse)
    cx.release(inverse)
    cx.issue('add', end, voltage, end)
    for bound, left, right in ((zero, zero, end), (limit, end, limit)):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', end, bound, outside)
        cx.release(outside)
    interior = cx.select(above_floor, end, 0.)
    committed = cx.select(below_limit, interior, limit)
    _release(cx, above_floor, below_limit, zero, end, interior)
    mean = cx.binary('add', voltage, committed)
    cx.issue('scale', mean, mean, .5)
    charge = cx.binary('mul', cap, committed)
    energy = cx.binary('mul', charge, committed)
    cx.issue('scale', energy, energy, .5)
    cx.issue('mul', delta, delta, mean)
    heat = cx.binary('mul_rows', shunt, dt)
    cx.issue('mul', heat, heat, mean)
    return (current, shunt, charge, committed, energy, delta), heat, scale, mean


def emit(cx, voltage, capacitance, voltage_limit, group_id, supply, drive, regen, timestep, connected):
    channels, incoming, demand, masks = _route(cx, group_id, connected, (supply, drive, regen), voltage.shape[0])
    state, heat, scale, mean = _advance(cx, voltage, capacitance, voltage_limit, timestep, incoming, demand)
    _release(cx, incoming, demand)
    terminal = cx.binary('fill', drive, 0.)
    for group, mask in enumerate(masks):
        scaled = cx.binary('mul_rows', channels[1], scale.rows(group, 1))
        cx.issue('copy_if', channels[1], scaled, mask)
        cx.issue('mul_rows', scaled, mask, mean.rows(group, 1))
        cx.issue('add', terminal, terminal, scaled)
        _release(cx, scaled, mask)
    _release(cx, scale, mean)
    works = tuple(cx.binary('mul_rows', channel, timestep) for channel in channels)
    for work in works:
        cx.issue('mul', work, work, terminal)
    cx.release(terminal)
    return (*channels, *state, *works, heat)


def build(m=None, G=1, *, groups, branches):
    """Specialize only the two capacities, never the wiring or material data."""
    if any(type(size) is not int or size < 1 for size in (groups, branches)):
        raise ValueError('expected positive group and branch counts')
    if m is not None:
        return m.cache((__name__, G, groups, branches), lambda: build(G=G, groups=groups, branches=branches))
    cx = conv.Context(G)
    sizes = (groups, groups, groups, branches, branches, branches, branches, 1, branches)
    inputs = tuple(cx.temp(size, 1, nl.int32 if name in ('group_id', 'connected') else nl.float32)
                   for name, size in zip(BINDING.reads, sizes, strict=True))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(voltage, capacitance, voltage_limit, group_id, supply_current, drive_current, regen_current,
               timestep, connected):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((voltage, capacitance, voltage_limit, group_id, supply_current,
                                      drive_current, regen_current, timestep, connected)):
            nisa.dma_copy(dst=slots[idx], src=source)
        conv.execute_ops(slots, ops)
        result = []
        for idx in outputs:
            out = nl.ndarray(shapes[idx], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(inputs)], types)


def run(voltage, capacitance, voltage_limit, group_id, supply_current, drive_current, regen_current,
        timestep, *, connected=True, G=1):
    """Simulate one step. IDs outside [0, groups) open the branch, independently per environment."""
    voltage, supply, drive, regen = map(np.asarray, (voltage, supply_current, drive_current, regen_current))
    if any(value.ndim != 2 or value.dtype != np.float32 for value in (voltage, supply, drive, regen)):
        raise ValueError('expected float32 voltage and current matrices')
    nenv, groups = voltage.shape
    if supply.shape != drive.shape or drive.shape != regen.shape or len(supply) != nenv:
        raise ValueError('inconsistent branch dimensions')
    ids, mask = np.asarray(group_id), np.asarray(connected)
    if ids.dtype.kind not in 'iu' or mask.dtype != np.bool_ or np.ndim(timestep):
        raise ValueError('expected integer IDs, boolean mask and scalar timestep')
    ids = ids.astype(np.int32, casting='same_value', copy=False)
    data = SimpleNamespace(nenv=nenv, voltage=voltage, capacitance=np.broadcast_to(capacitance, voltage.shape),
                           voltage_limit=np.broadcast_to(voltage_limit, voltage.shape),
                           group_id=np.broadcast_to(ids, supply.shape), connected=np.broadcast_to(mask, supply.shape),
                           supply_current=supply, drive_current=drive, regen_current=regen,
                           timestep=np.broadcast_to(timestep, (nenv,)))
    kernel = build(G=G, groups=groups, branches=supply.shape[1])
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    if not batches:
        return DCLinkResult(*(np.empty_like(value) for value in
                              (supply,) * 3 + (voltage,) * 6 + (supply,) * 3 + (voltage,)))
    return DCLinkResult(*(np.concatenate(parts).reshape(-1, parts[0].shape[2])[:nenv]
                          for parts in zip(*batches, strict=True)))
