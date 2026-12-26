"""Runtime actuator routing and regenerative bus settlement on resident tiles."""

from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('regen_diversion', (
    'actuator_moment', 'qvel', 'requested_force', 'group_slots', 'energy', 'capacity', 'charge_limit',
    'dump_limit', 'temperature', 'dt', 'ambient', 'heat_capacity', 'conductance', 'onset', 'cutoff'), (
    'actuator_velocity', 'actuator_force', 'unmet_force', 'qfrc_actuator', 'shaft_power', 'shared_power',
    'supply_power', 'charge_power', 'dump_power', 'energy', 'temperature'))
_Data = make_data_class(BINDING.reads + BINDING.writes[:-2])


@dataclass(frozen=True)
class DiversionSpec:
    nu: int
    nv: int
    ngroup: int
    nslot: int
    _cache: dict = field(default_factory=dict, compare=False, repr=False, init=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def bind(actuator_moment, qvel, requested_force, group_slots, energy, capacity, charge_limit,
         dump_limit, temperature, dt, ambient, heat_capacity, conductance, onset, cutoff):
    """Return static dimensions and Data; slots may be shared or per environment."""
    moment, velocity, request = map(np.asarray, (actuator_moment, qvel, requested_force))
    nenv, nu, nv = moment.shape
    if velocity.shape != (nenv, nv) or request.shape != (nenv, nu):
        raise ValueError('inconsistent transmission shapes')
    if any(array.dtype != np.float32 for array in (moment, velocity, request)):
        raise TypeError('expected float32 transmission inputs')
    slots = np.asarray(group_slots)
    if slots.ndim not in (2, 3) or slots.dtype.kind not in 'iu' or (slots < -1).any() or (slots >= nu).any():
        raise ValueError('invalid group slots')
    ngroup, nslot = slots.shape[-2:]
    if min(nu, nv, ngroup, nslot) < 1:
        raise ValueError('expected positive dimensions; use -1 for empty groups')
    for table in slots.reshape(-1, ngroup, nslot):
        members = table[table >= 0]
        if np.unique(members).size != members.size:
            raise ValueError('duplicate actuator')
    slots = np.broadcast_to(slots, (nenv, ngroup, nslot))
    if np.asarray(dt).ndim != 0:
        raise ValueError('expected scalar timestep')
    values = (energy, capacity, charge_limit, dump_limit, temperature, dt, ambient, heat_capacity,
              conductance, onset, cutoff)
    params = tuple(np.broadcast_to(np.asarray(value, np.float32), (nenv, ngroup)) for value in values)
    if not all(np.isfinite(value).all() for value in (moment, velocity, request, *params)):
        raise ValueError('expected finite inputs')
    stored, cap, rate, dump, _, step, _, mass, cooling, warm, hot = params
    if ((stored < 0).any() or (stored > cap).any() or (rate < 0).any() or (dump < 0).any()
            or (step <= 0).any() or (mass <= 0).any() or (cooling < 0).any() or (warm >= hot).any()):
        raise ValueError('invalid bus parameters')
    outputs = (np.empty_like(array) for array in (request, request, request, velocity, request, *params[:4]))
    return DiversionSpec(nu, nv, ngroup, nslot), _Data(nenv, np.float32, moment, velocity, request, slots,
                                                      *params, *outputs)


def _vector(cx, op, left, right):
    result = cx.temp(*left.shape)
    operand = right.ref() if isinstance(right, _conv.Tile) else right
    cx.ops.append((op, result.ref(), left.ref(), operand))
    cx.instructions['Vector'] += 1
    return result


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'match':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'weight':
            data = _conv._view(slots, left)
            weight = _conv._view(slots, right).broadcast(2, data.shape[2]).broadcast(3, data.shape[3])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=data, data2=weight,
                               op=nl.multiply, engine=nisa.vector_engine)
        elif op in ('minimum', 'maximum'):
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.minimum if op == 'minimum' else nl.maximum,
                               engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _thermal(cx, fields, dump, one):
    binary = cx.binary
    mass, step = fields['heat_capacity'], fields['dt']
    decay = emit_div(cx, binary('mul', fields['conductance'], step), mass)
    small = binary('le', decay, 0.5)
    local = cx.select(small, decay, 0.)
    gain = binary('fill', decay, 1 / 362880)
    for coefficient in (-1 / 40320, 1 / 5040, -1 / 720, 1 / 120, -1 / 24, 1 / 6, -0.5, 1.):
        cx.issue('mul', gain, gain, local)
        cx.issue('offset', gain, gain, coefficient)
    fraction = binary('sub', one, emit_exp(cx, binary('neg', decay)))
    ratio = emit_div(cx, fraction, cx.select(small, one, decay))
    cx.issue('copy_if', fraction, binary('mul', gain, local), small)
    cx.issue('copy_if', ratio, gain, small)
    start = fields['temperature']
    cooling = binary('mul', binary('sub', fields['ambient'], start), fraction)
    heating = binary('mul', emit_div(cx, binary('mul', dump, step), mass), ratio)
    return binary('add', binary('add', start, cooling), heating)


def _settle(cx, fields, drive, regen):
    binary = cx.binary

    def minimum(left, right):
        return _vector(cx, 'minimum', left, right)

    zero, one = binary('fill', drive, 0.), binary('fill', drive, 1.)
    shared = minimum(drive, regen)
    fields['shared_power'] = shared
    fields['supply_power'] = binary('sub', drive, shared)
    surplus = binary('sub', regen, shared)
    capacity, stored, step = fields['capacity'], fields['energy'], fields['dt']
    room = emit_div(cx, binary('sub', capacity, stored), step)
    charge = minimum(surplus, minimum(room, fields['charge_limit']))
    fields['charge_power'] = charge
    updated = minimum(capacity, binary('add', stored, binary('mul', charge, step)))
    fields['energy'] = cx.select(binary('greater', room, charge), updated, capacity)
    cutoff = fields['cutoff']
    fade = emit_div(cx, binary('sub', cutoff, fields['temperature']), binary('sub', cutoff, fields['onset']))
    fade = minimum(one, _vector(cx, 'maximum', zero, fade))
    remaining = binary('sub', surplus, charge)
    dump = minimum(remaining, binary('mul', fields['dump_limit'], fade))
    fields['dump_power'] = dump
    fields['temperature'] = _thermal(cx, fields, dump, one)
    limited = binary('greater', remaining, dump)
    accepted = minimum(regen, binary('add', binary('add', shared, charge), dump))
    scale = emit_div(cx, accepted, cx.select(limited, regen, one))
    return cx.select(limited, scale, one)


def emit(cx, model):
    fields, binary = cx.fields, cx.binary
    moment, request = fields['actuator_moment'], fields['requested_force']
    speed, force = fields['actuator_velocity'], fields['actuator_force']
    products = binary('mul_rows', moment, fields['qvel'])
    cx.issue('sum_cols', speed, products)
    cx.release(products)
    power = binary('mul', speed, request)
    routed = binary('fill', fields['group_slots'], 0.)
    memberships = []
    for axis in range(model.nu):
        mask = _vector(cx, 'match', fields['group_slots'], axis)
        member = cx.temp(model.ngroup, 1)
        cx.issue('sum_cols', member, mask)
        memberships.append(member)
        contribution = _vector(cx, 'weight', mask, power.rows(axis, 1))
        cx.issue('add', routed, routed, contribution)
        cx.release(contribution)
        cx.release(mask)
    drive = binary('fill', fields['energy'], 0.)
    regen = binary('copy', drive)
    zero = binary('copy', drive)
    for position in range(model.nslot):
        watts = routed.cols(position)
        negative = binary('neg', watts)
        for total, signed in ((drive, watts), (regen, negative)):
            positive = _vector(cx, 'maximum', signed, zero)
            cx.issue('add', total, total, positive)
            cx.release(positive)
        cx.release(negative)
    cx.release(routed)
    cx.release(zero)
    scale = _settle(cx, fields, drive, regen)
    cx.issue('fill', force, force, 0.)
    load = fields['qfrc_actuator']
    cx.issue('fill', load, load, 0.)
    for axis, member in enumerate(memberships):
        target = force.rows(axis, 1)
        demand = request.rows(axis, 1)
        braking = binary('lt', power.rows(axis, 1), 0.)
        reduced = binary('mul_rows', scale, demand)
        selected = binary('fill', demand, 0.)
        for group in range(model.ngroup):
            present = member.rows(group, 1)
            cx.issue('copy_if', target, demand, present)
            cx.issue('copy_if', selected, reduced.rows(group, 1), present)
        cx.issue('copy_if', target, selected, braking)
        term = _vector(cx, 'weight', moment.rows(axis, 1), target)
        cx.issue('add', load, load, term)
        for tile in (member, braking, reduced, selected, term):
            cx.release(tile)
    cx.issue('sub', fields['unmet_force'], request, force)
    cx.issue('mul', fields['shaft_power'], speed, force)


def build(m: DiversionSpec, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, width):
    cx = _conv.Context(width)
    shapes = {'actuator_moment': (model.nu, model.nv), 'group_slots': (model.ngroup, model.nslot),
              'qvel': (1, model.nv), 'qfrc_actuator': (1, model.nv)}
    for name in ('requested_force', 'actuator_velocity', 'actuator_force', 'unmet_force', 'shaft_power'):
        shapes[name] = (model.nu, 1)
    for name in BINDING.reads + BINDING.writes[:5]:
        dtype = nl.int32 if name == 'group_slots' else nl.float32
        cx.fields[name] = cx.temp(*shapes.get(name, (model.ngroup, 1)), dtype)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(actuator_moment, qvel, requested_force, group_slots, energy, capacity, charge_limit,
               dump_limit, temperature, dt, ambient, heat_capacity, conductance, onset, cutoff):
        inputs = (actuator_moment, qvel, requested_force, group_slots, energy, capacity, charge_limit,
                  dump_limit, temperature, dt, ambient, heat_capacity, conductance, onset, cutoff)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name == 'group_slots' else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, width, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], input_dtypes=types)
