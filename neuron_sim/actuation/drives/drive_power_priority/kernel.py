"""Priority reservations on dynamic supplies. Saturated means positive demand at its effective limit."""

from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('drive_power_priority',
                  ('actuator_moment', 'qvel', 'candidate_force', 'group_slots', 'drive_budget', 'minimum_power',
                   'priority', 'weight', 'power_limit', 'drive_efficiency', 'enabled'),
                  ('actuator_velocity', 'actuator_force', 'qfrc_actuator', 'requested_power', 'allocated_power',
                   'unmet_power', 'group_used', 'saturated'))
_Frame = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class PowerSpec:
    nu: int
    nv: int
    groups: int
    slots: int
    _kernels: dict = field(default_factory=dict, compare=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(actuator_moment, qvel, candidate_force, group_slots, drive_budget, minimum_power, priority,
         weight=1, power_limit=np.inf, drive_efficiency=1, enabled=True):
    """Pack inputs for run_segment without specializing on any runtime value."""
    moment, speed, force = map(np.asarray, (actuator_moment, qvel, candidate_force))
    nenv, nu, nv = moment.shape
    if speed.shape != (nenv, nv) or force.shape != (nenv, nu) or any(
            value.dtype != np.float32 for value in (moment, speed, force)):
        raise ValueError('expected matching float32 state')
    slots, levels, active = map(np.asarray, (group_slots, priority, enabled))
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or (slots < -1).any() or (slots >= nu).any():
        raise ValueError('invalid group slots')
    members = slots[slots >= 0]
    if len(np.unique(members)) != len(members):
        raise ValueError('duplicate actuator')
    if (levels.dtype.kind not in 'iu' or (levels < -2147483648).any() or (levels > 2147483647).any()
            or active.dtype != np.bool_):
        raise ValueError('expected int32 priorities and boolean enabled')
    spec = PowerSpec(nu, nv, *slots.shape)
    group_shape = (nenv, spec.groups)
    active = np.broadcast_to(active, force.shape)
    listed = active[:, members]
    if not (np.isfinite(speed).all() and np.isfinite(moment[:, members][listed]).all()
            and np.isfinite(force[:, members][listed]).all()):
        raise ValueError('nonfinite active state')

    def parameter(value, shape=force.shape):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    budget = parameter(drive_budget, group_shape)
    minimum, weights, cap, efficiency = map(parameter, (minimum_power, weight, power_limit, drive_efficiency))
    if (not all(np.isfinite(value).all() and (value >= 0).all() for value in (budget, minimum, weights, efficiency))
            or not (cap >= 0).all() or (weights == 0).any() or (efficiency == 0).any() or (efficiency > 1).any()):
        raise ValueError('invalid supply parameters')
    outputs = [np.empty_like(force), np.empty_like(force), np.empty_like(speed), np.empty_like(force),
               np.empty_like(force), np.empty_like(force), np.empty_like(budget), np.empty(force.shape, bool)]
    return spec, _Frame(nenv, np.float32, moment, speed, force, np.broadcast_to(slots, (nenv, *slots.shape)),
                        budget, minimum, np.broadcast_to(levels, force.shape), weights, cap, efficiency,
                        active, *outputs)


def execute_ops(tiles, ops):
    for kind, dest, left, right in ops:
        if kind == 'rank':
            source = _conv._view(tiles, left)
            pivot = _conv._view(tiles, right).broadcast(3, source.shape[3])
            nisa.tensor_tensor(dst=_conv._view(tiles, dest), data1=pivot, data2=source,
                               op=nl.less, engine=nisa.engine.gpsimd)
        elif kind == 'transpose':
            nisa.tensor_copy(dst=_conv._view(tiles, dest), src=_conv._view(tiles, left).permute((0, 1, 3, 2)),
                             engine=nisa.vector_engine)
        elif kind == 'positive':
            nisa.tensor_scalar(dst=_conv._view(tiles, dest), data=_conv._view(tiles, left), op0=nl.maximum,
                               operand0=0., engine=nisa.vector_engine)
        elif kind == 'minimum':
            nisa.tensor_tensor(dst=_conv._view(tiles, dest), data1=_conv._view(tiles, left),
                               data2=_conv._view(tiles, right), op=nl.minimum, engine=nisa.vector_engine)
        else:
            _convex.execute_ops(tiles, ((kind, dest, left, right),))


class _Work(_convex._Work):
    def transpose(self, tile):
        return self.extra('transpose', self.temp(*reversed(tile.shape)), tile)

    def positive(self, tile):
        return self.extra('positive', self.temp(*tile.shape), tile)

    def minimum(self, left, right):
        return self.extra('minimum', self.temp(*left.shape), left, right)

    def sum_rows(self, tile):
        return self.transpose(self.sum(self.transpose(tile)))


def _membership(cx, slots, priority):
    """Turn exact signed comparisons into small ranks. Equal priorities have equal rank."""
    work = _Work(cx)
    width = priority.shape[1]
    member = cx.temp(slots.shape[0], width)
    rank = cx.temp(1, width)
    higher = cx.temp(1, width, nl.int32)
    for index in range(width):
        match = work.op('lt', work.op('abs', work.op('offset', slots, -float(index))), .5)
        cx.issue('sum_cols', member.cols(index), match)
        cx.ops.append(('rank', higher.ref(), priority.ref(), priority.cols(index).ref()))
        cx.instructions['GpSimd'] += 1
        cx.issue('sum_cols', rank.cols(index), work.op('copy', higher))
        work.keep()
    cx.release(higher)
    return member, rank


def _share(cx, limit, weight, budget, rounds):
    """Each nonfinal round freezes at least one more member per unfinished group."""
    work = _Work(cx)
    op = work.op
    pending = op('greater', limit, op('fill', limit, 0.))
    for _ in range(rounds):
        frozen = work.choose(pending, op('fill', limit, 0.), limit)
        available = work.positive(op('sub', budget, work.sum(frozen)))
        weights = op('mul', pending, weight)
        total = work.sum(weights)
        valid = op('greater', total, op('fill', total, 0.))
        inverse = work.own(emit_recip_or(cx, total, valid, 0.))
        share = op('mul', op('mul', weights, inverse), available)
        pending = op('mul', pending, op('greater', limit, share))
        work.keep(pending, share)
    result = work.choose(pending, share, limit)
    work.keep(result)
    return result


def _allocate(cx, member, rank, request, cap, minimum, weight, budget, rounds):
    work = _Work(cx)
    op = work.op
    limit = op('mul', member, work.minimum(request, cap))
    floor = work.minimum(limit, work.expand(minimum, limit.shape))
    sentinel = float(rank.shape[1])
    ranks = work.choose(member, work.expand(rank, member.shape), sentinel)
    reserved = op('fill', limit, 0.)
    partial = op('fill', limit, 0.)
    remaining = budget
    for _ in range(rounds):
        best = work.temp(member.shape[0], 1)
        cx.issue('min_cols', best, ranks)
        tier = work.equal(ranks, best)
        need = op('mul', tier, floor)
        total = work.sum(need)
        short = op('greater', total, remaining)
        partial = work.choose(op('mul', short, op('greater', remaining, op('fill', remaining, 0.))), need, partial)
        reserved = work.choose(short, reserved, op('add', reserved, need))
        remaining = work.positive(op('sub', remaining, total))
        ranks = work.choose(tier, op('fill', ranks, sentinel), ranks)
        floor = op('sub', floor, need)
        work.keep(limit, floor, ranks, reserved, partial, remaining)
    available = work.positive(op('sub', budget, work.sum(reserved)))
    split = work.own(_share(cx, partial, weight, available, rounds))
    reserved = op('add', reserved, split)
    extra = work.own(_share(cx, op('sub', limit, reserved), op('sub', request, reserved), remaining, rounds))
    constrained = op('greater', work.sum(limit), budget)
    power = work.choose(constrained, work.minimum(limit, op('add', reserved, extra)), limit)
    allocated, used = work.sum_rows(power), work.sum(power)
    work.keep(allocated, used)
    return allocated, used


def _exact_seed(cx, denominator):
    return cx.binary('recip_exact', denominator)


def emit(cx, model):
    moment, speed, candidate, slots, budget, minimum, priority, weight, cap, efficiency, enabled = (
        cx.fields[name] for name in BINDING.reads)
    work = _Work(cx)
    op = work.op
    member, rank = _membership(cx, slots, priority)
    active = op('mul', work.sum_rows(member), enabled)
    moment = work.choose(work.transpose(active), moment, 0.)
    candidate = work.choose(active, candidate, 0.)
    velocity = work.transpose(work.sum(op('mul', moment, speed)))
    request = work.own(emit_div(cx, work.positive(op('mul', velocity, candidate)), efficiency,
                               seed=_exact_seed, steps=0))
    allocated, used = _allocate(cx, member, rank, request, cap, minimum, weight, budget, model.slots)
    cx.release(member)
    cx.release(rank)
    limited = op('greater', request, allocated)
    safe = work.choose(limited, velocity, 1.)
    reduced = work.own(emit_div(cx, op('mul', allocated, efficiency), safe))
    force = work.choose(limited, reduced, candidate)
    load = work.sum_rows(op('mul', moment, work.transpose(force)))
    unmet = op('sub', request, allocated)
    below = op('greater', work.minimum(request, cap), allocated)
    saturated = work.temp(1, model.nu, nl.int32)
    cx.issue('copy', saturated, op('mul', op('lt', below, .5), op('greater', request, op('fill', request, 0.))))
    outputs = velocity, force, load, request, allocated, unmet, used, saturated
    work.keep(*outputs)
    return dict(zip(BINDING.writes, outputs, strict=True))


def build(m: PowerSpec, G=1) -> _conv.Kernel:
    if min(m.nu, m.nv, m.groups, m.slots) < 1:
        raise ValueError('expected positive static dimensions')
    cx = _conv.Context(G)
    shapes = ((m.nu, m.nv), (1, m.nv), (1, m.nu), (m.groups, m.slots), (m.groups, 1)) + ((1, m.nu),) * 6
    integer = ('group_slots', 'priority', 'enabled')
    for name, shape in zip(BINDING.reads, shapes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integer else nl.float32)
    outputs = emit(cx, m)
    targets = tuple(outputs[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(moment, speed, force, slots, budget, minimum, priority, weight, cap, efficiency, enabled):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (moment, speed, force, slots, budget, minimum, priority, weight, cap, efficiency, enabled)
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=value)
        execute_ops(tiles, ops)
        results = tuple(nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in targets)
        for index, target in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=tiles[target])
        return results

    cx.instructions['DMA'] = len(BINDING.reads) + len(targets)
    types = tuple(np.int32 if name in integer else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)
