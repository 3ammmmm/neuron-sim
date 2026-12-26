"""One interval of dynamically routed elastic storage, given measured shaft speeds."""

from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

_AXES = ('actuator_velocity', 'requested_force', 'group_id', 'valid', 'bypass')
_GROUPS = ('energy', 'capacity', 'charge_limit', 'discharge_limit', 'dt', 'charge_efficiency',
           'discharge_efficiency', 'reset', 'reset_energy')
_INTEGER = ('group_id', 'valid', 'bypass', 'reset', 'limited')
BINDING = Binding('drive_energy_store', ('actuator_moment', *_AXES, *_GROUPS),
                  ('actuator_force', 'unmet_force', 'shaft_power', 'limited', 'qfrc_actuator',
                   'charge_power', 'discharge_power', 'loss', 'bypass_work', 'energy'))
_Data = make_data_class(BINDING.reads + BINDING.writes[:-1])


@dataclass(frozen=True)
class StoreSpec:
    nu: int
    nv: int
    ngroup: int
    _kernels: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self):
        if min(self.nu, self.nv, self.ngroup) < 1:
            raise ValueError('expected positive store dimensions')


def bind(actuator_moment, actuator_velocity, requested_force, group_id, valid, energy, capacity,
         charge_limit, discharge_limit, dt, *, charge_efficiency=1, discharge_efficiency=1,
         bypass=False, reset=False, reset_energy=0):
    """Bind float32 ports. Energy is [environment, group]; invalid axes need no group ID."""
    nenv, nu, nv = actuator_moment.shape
    axes = (nenv, nu)
    if energy.ndim != 2 or len(energy) != nenv or actuator_velocity.shape != axes or requested_force.shape != axes:
        raise ValueError('inconsistent store dimensions')
    if any(value.dtype != np.float32 for value in (actuator_moment, actuator_velocity, requested_force, energy)):
        raise TypeError('expected float32 transmission and history')
    if any(np.asarray(value).dtype != np.bool_ for value in (valid, bypass, reset)):
        raise TypeError('expected boolean masks')
    if np.asarray(group_id).dtype.kind not in 'iu':
        raise TypeError('expected integer group IDs')
    routing = [np.broadcast_to(value, axes) for value in (group_id, valid, bypass)]
    parameters = [np.broadcast_to(np.asarray(value, np.float32), energy.shape) for value in
                  (capacity, charge_limit, discharge_limit, dt, charge_efficiency, discharge_efficiency)]
    return _Data(nenv, np.float32, actuator_moment, actuator_velocity, requested_force, *routing, energy,
                 *parameters, np.broadcast_to(reset, energy.shape),
                 np.broadcast_to(np.asarray(reset_energy, np.float32), energy.shape),
                 *(np.empty(axes, np.float32) for _ in range(3)), np.empty(axes, bool),
                 np.empty((nenv, nv), np.float32), *(np.empty_like(energy) for _ in range(4)))


def _sum_rows(cx, target, source):
    cx.issue('copy', target, source.rows(0, 1))
    for axis in range(1, source.shape[0]):
        cx.issue('add', target, target, source.rows(axis, 1))


def _totals(cx, power, members, charge, discharge):
    signed = cx.select(members, power, 0.)
    negative = cx.binary('lt', signed, 0.)
    braking = cx.select(negative, signed, 0.)
    cx.issue('sub', signed, signed, braking)
    cx.issue('neg', braking, braking)
    _sum_rows(cx, charge, braking)
    _sum_rows(cx, discharge, signed)
    for tile in (negative, braking, signed):
        cx.release(tile)


def _budget(cx, demand, limit, enabled):
    over = cx.binary('greater', demand, limit)
    capped = cx.select(over, limit, demand)
    allowed = cx.select(enabled, capped, 0.)
    cx.release(over)
    cx.release(capped)
    return allowed


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _scale(cx, demand, allowed, excess, headroom, rate):
    boundary = _divide(cx, headroom, rate)
    cx.issue('copy_if', allowed, boundary, excess)
    cx.release(boundary)
    limited = cx.binary('greater', demand, allowed)
    safe = cx.select(limited, demand, 1.)
    ratio = _divide(cx, allowed, safe)
    scale = cx.select(limited, ratio, 1.)
    for tile in (limited, safe, ratio, headroom, allowed, demand):
        cx.release(tile)
    return scale


def _allocate(cx, braking, driving, start, gain, cost):
    params = cx.fields
    capacity = params['capacity']
    room = cx.binary('sub', capacity, start)
    zero = cx.binary('fill', start, 0.)
    enabled = cx.binary('greater', capacity, zero)
    incoming = _budget(cx, braking, params['charge_limit'], enabled)
    outgoing = _budget(cx, driving, params['discharge_limit'], enabled)
    deposit = cx.binary('mul', incoming, gain)
    withdrawal = cx.binary('mul', outgoing, cost)
    delta = cx.binary('sub', deposit, withdrawal)
    floor = cx.binary('neg', start)
    over = cx.binary('greater', delta, room)
    under = cx.binary('greater', floor, delta)
    interior_low = cx.binary('greater', delta, floor)
    interior_high = cx.binary('greater', room, delta)
    scale_in = _scale(cx, braking, incoming, over, cx.binary('add', room, withdrawal), gain)
    scale_out = _scale(cx, driving, outgoing, under, cx.binary('add', start, deposit), cost)
    for tile in (room, zero, enabled, deposit, withdrawal, delta, floor, over, under):
        cx.release(tile)
    return scale_in, scale_out, interior_low, interior_high


def _commit(cx, start, gain, cost, above_floor, below_ceiling):
    params = cx.fields
    charge, discharge, loss = (params[name] for name in ('charge_power', 'discharge_power', 'loss'))
    end = params['energy'] = cx.temp(*start.shape)
    deposit = cx.binary('mul', charge, gain)
    withdrawal = cx.binary('mul', discharge, cost)
    change = cx.binary('sub', deposit, withdrawal)
    cx.issue('add', change, start, change)
    capacity = params['capacity']
    over = cx.binary('greater', change, capacity)
    cx.issue('copy_if', change, capacity, over)
    interior = cx.select(below_ceiling, change, capacity)
    cx.issue('fill', end, end, 0.)
    positive = cx.binary('greater', interior, end)
    cx.issue('mul', positive, positive, above_floor)
    cx.issue('copy_if', end, interior, positive)
    one = cx.binary('fill', start, 1.)
    cx.issue('sub', change, one, params['charge_efficiency'])
    cx.issue('mul', deposit, charge, params['dt'])
    cx.issue('mul', loss, deposit, change)
    cx.issue('sub', change, one, params['discharge_efficiency'])
    cx.issue('mul', withdrawal, withdrawal, change)
    cx.issue('add', loss, loss, withdrawal)
    for tile in (deposit, withdrawal, change, over, interior, positive, one):
        cx.release(tile)


def emit(cx, model):
    """Route by per-lane ID, then settle the ledger from accepted forces only."""
    fields = cx.fields
    speed, request, ids, valid, bypass = (fields[name] for name in _AXES)
    force, power = fields['actuator_force'], fields['shaft_power']
    demand = cx.binary('mul', speed, request)
    zero = cx.binary('fill', demand, 0.)
    cx.issue('copy_if', demand, zero, bypass)
    braking = cx.binary('lt', demand, 0.)
    driving = cx.binary('greater', demand, zero)
    cx.issue('fill', force, force, 0.)
    history = cx.select(fields['reset'], fields['reset_energy'], fields['energy'])
    gain = cx.binary('mul', fields['dt'], fields['charge_efficiency'])
    cost = _divide(cx, fields['dt'], fields['discharge_efficiency'])
    total_in, total_out = cx.temp(model.ngroup, 1), cx.temp(model.ngroup, 1)
    routes = []
    for group in range(model.ngroup):
        lower = cx.binary('ge', ids, group)
        upper = cx.binary('le', ids, group)
        cx.issue('mul', lower, lower, upper)
        members = cx.select(valid, lower, 0.)
        cx.release(lower)
        cx.release(upper)
        routes.append(members)
        _totals(cx, demand, members, total_in.rows(group, 1), total_out.rows(group, 1))
    cx.release(demand)
    scale_in, scale_out, above, below = _allocate(cx, total_in, total_out, history, gain, cost)
    for group, members in enumerate(routes):
        accepted = cx.binary('copy', request)
        for mask, scale in ((braking, scale_in), (driving, scale_out)):
            scaled = cx.binary('mul_rows', request, scale.rows(group, 1))
            cx.issue('copy_if', accepted, scaled, mask)
            cx.release(scaled)
        cx.issue('copy_if', force, accepted, members)
        cx.release(accepted)
    cx.issue('mul', power, speed, force)
    external = cx.select(bypass, power, 0.)
    stored = cx.select(bypass, zero, power)
    for group, members in enumerate(routes):
        _totals(cx, stored, members, fields['charge_power'].rows(group, 1), fields['discharge_power'].rows(group, 1))
        work = fields['bypass_work'].rows(group, 1)
        selected = cx.select(members, external, 0.)
        _sum_rows(cx, work, selected)
        cx.release(selected)
        cx.release(members)
    cx.issue('mul', fields['bypass_work'], fields['bypass_work'], fields['dt'])
    _commit(cx, history, gain, cost, above, below)
    for tile in (history, gain, cost, above, below, scale_in, scale_out, external, stored, braking, driving):
        cx.release(tile)
    cx.issue('sub', fields['unmet_force'], request, force)
    diff = cx.binary('abs', fields['unmet_force'])
    cx.issue('greater', fields['limited'], diff, zero)
    load = fields['qfrc_actuator']
    for dof in range(model.nv):
        terms = cx.binary('mul', fields['actuator_moment'].cols(dof), force)
        _sum_rows(cx, load.cols(dof), terms)
        cx.release(terms)
    cx.release(diff)
    cx.release(zero)


def build(m: StoreSpec, G=1) -> _conv.Kernel:
    key = (__name__, G)
    if key not in m._kernels:
        m._kernels[key] = _build(m, G)
    return m._kernels[key]


def _build(model, width):
    cx = _conv.Context(width)
    for name in BINDING.reads + BINDING.writes[:-1]:
        shape = (model.ngroup, 1)
        if name in _AXES or name in BINDING.writes[:4]:
            shape = (model.nu, 1)
        elif name == 'actuator_moment':
            shape = (model.nu, model.nv)
        elif name == 'qfrc_actuator':
            shape = (1, model.nv)
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(moment, speed, request, ids, valid, bypass, energy, capacity, charge_limit, discharge_limit,
               dt, eta_in, eta_out, reset, reset_energy):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (moment, speed, request, ids, valid, bypass, energy, capacity, charge_limit, discharge_limit,
                  dt, eta_in, eta_out, reset, reset_energy)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    types = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, width, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], input_dtypes=types)
