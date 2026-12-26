"""Bidirectional mechanical power limits on standalone transmission tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding(
    "drive_power", ("actuator_moment", "qvel", "candidate_force", "drive_budget", "regen_budget", "enabled"),
    ("actuator_velocity", "actuator_force", "qfrc_actuator", "shaft_power", "drive_used", "regen_used",
     "drive_limited", "regen_limited", "limited"),
)


def _sum_groups(cx, groups, values):
    result = cx.temp(len(groups), values.shape[1])
    cx.issue("fill", result, result, 0.)
    for group, members in enumerate(groups):
        total = result.rows(group, 1)
        for channel in members:
            cx.issue("add", total, total, values.rows(channel, 1))
    return result


def _split(cx, power):
    pair = cx.temp(power.shape[0], 2)
    cx.issue("copy", pair.cols(0), power)
    cx.issue("neg", pair.cols(1), power)
    negative = cx.binary("lt", pair, 0.)
    zero = cx.binary("fill", pair, 0.)
    cx.issue("copy_if", pair, zero, negative)
    cx.release(zero)
    cx.release(negative)
    return pair


def emit(cx, groups, moment, qvel, candidate, drive, regen, enabled):
    """Emit a static group reduction and both transmission products into one context."""
    nu, nv = moment.shape
    owners = [None] * nu
    for group, channels in enumerate(groups):
        for channel in channels:
            owners[channel] = group
    active = cx.temp(nu, 1, nl.int32)
    cx.issue("copy", active, enabled)
    for channel, owner in enumerate(owners):
        if owner is None:
            row = active.rows(channel, 1)
            cx.issue("fill", row, row, 0)
            owners[channel] = 0
    force = cx.select(active, candidate, 0.)
    matrix = cx.binary("fill", moment, 0.)
    for col in range(nv):
        cx.issue("copy_if", matrix.cols(col), moment.cols(col), active)
    cx.release(active)
    terms = cx.binary("mul_rows", matrix, qvel)
    velocity = cx.temp(nu, 1)
    cx.issue("sum_cols", velocity, terms)
    cx.release(terms)
    power = cx.binary("mul", velocity, force)
    demand = _split(cx, power)
    total = _sum_groups(cx, groups, demand)
    budget = cx.temp(len(groups), 2)
    cx.issue("copy", budget.cols(0), drive)
    cx.issue("copy", budget.cols(1), regen)
    excess = cx.binary("greater", total, budget)
    safe = cx.select(excess, total, 1.)
    cx.release(total)
    ratio = emit_div(cx, budget, safe)
    cx.release(safe)
    cx.release(budget)
    scales = _conv.gather_static(cx, ratio, owners)
    cx.release(ratio)
    over = _conv.gather_static(cx, excess, owners)
    flags = []
    for direction in range(2):
        flag = cx.temp(len(groups), 1, nl.int32)
        cx.issue("copy", flag, excess.cols(direction))
        flags.append(flag)
    cx.release(excess)
    zero = cx.binary("fill", demand, 0.)
    affected = cx.binary("greater", demand, zero)
    cx.release(zero)
    cx.release(demand)
    cx.issue("mul", affected, affected, over)
    cx.release(over)
    limited = cx.temp(nu, 1, nl.int32)
    cx.issue("add", limited, affected.cols(0), affected.cols(1))
    for direction in range(2):
        scaled = cx.binary("mul", force, scales.cols(direction))
        cx.issue("copy_if", force, scaled, affected.cols(direction))
        cx.release(scaled)
    cx.release(affected)
    cx.release(scales)
    cx.issue("mul", power, velocity, force)
    actual = _split(cx, power)
    usage = _sum_groups(cx, groups, actual)
    cx.release(actual)
    used = [cx.binary("copy", usage.cols(direction)) for direction in range(2)]
    cx.release(usage)
    for col in range(nv):
        cx.issue("mul", matrix.cols(col), matrix.cols(col), force)
    load = cx.binary("copy", matrix.rows(0, 1))
    for channel in range(1, nu):
        cx.issue("add", load, load, matrix.rows(channel, 1))
    cx.release(matrix)
    return velocity, force, load, power, *used, *flags, limited


def build(m=None, G=1, *, nu=None, nv=None, group_slots=None):
    """Specialize for channel membership only; all transmission values are runtime inputs."""
    if m is not None:
        nu, nv = int(m.nu), int(m.nv)
        if group_slots is None:
            group_slots = m.group_slots
    if not nu or not nv or nu < 0 or nv < 0:
        raise ValueError("expected positive transmission dimensions")
    slots = np.asarray(group_slots)
    if slots.ndim != 2 or not len(slots) or slots.dtype.kind not in 'iu':
        raise ValueError("expected groups of actuator indices or -1")
    rows = slots.tolist()
    if any(channel < -1 or channel >= nu for row in rows for channel in row):
        raise ValueError("out of range actuator index")
    groups = tuple(tuple(channel for channel in row if channel >= 0) for row in rows)
    members = [channel for row in groups for channel in row]
    if len(set(members)) != len(members):
        raise ValueError("duplicate actuator in group slots")
    if m is not None:
        return m.cache((__name__, G, groups), lambda: build(G=G, nu=nu, nv=nv, group_slots=slots))
    cx = _conv.Context(G)
    inputs = (cx.temp(nu, nv), cx.temp(1, nv), cx.temp(nu, 1), cx.temp(len(groups), 1),
              cx.temp(len(groups), 1), cx.temp(nu, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, groups, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")

    @nki.jit
    def kernel(actuator_moment, qvel, candidate_force, drive_budget, regen_budget, enabled):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((actuator_moment, qvel, candidate_force, drive_budget, regen_budget, enabled)):
            nisa.dma_copy(dst=tiles[index], src=source)
        _conv.execute_ops(tiles, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=tiles[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 5 + (np.int32,))
