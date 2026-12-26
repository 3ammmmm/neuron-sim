"""Grouped Thevenin sources with runtime loads and RC state on NKI."""

from functools import wraps

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding

BINDING = Binding("drive_source_polarization",
                  ("requested_power", "previous", "timestep", "open_voltage", "resistance",
                   "polarization_resistance", "time_constant", "voltage_min", "voltage_max",
                   "discharge_limit", "charge_limit"),
                  ("electrical_power", "bus_power", "bus_voltage", "current", "source_power",
                   "loss", "capacitor_power", "unmet_power", "history"))


def _requests(cx, request, groups):
    packed = cx.temp(len(groups), max(1, max(map(len, groups))))
    cx.issue("fill", packed, packed, 0.)
    for group, members in enumerate(groups):
        for column, drive in enumerate(members):
            cx.issue("copy", packed.rows(group, 1).cols(column), request.rows(drive, 1))
    negative = cx.binary("lt", packed, 0.)
    regen = cx.select(negative, packed, 0.)
    cx.release(negative)
    cx.issue("sub", packed, packed, regen)
    draw = cx.temp(len(groups), 1)
    returned = cx.temp(len(groups), 1)
    cx.issue("sum_cols", draw, packed)
    cx.issue("sum_cols", returned, regen)
    cx.issue("neg", returned, returned)
    cx.release(packed)
    cx.release(regen)
    return draw, returned


def _stage(function):
    """Release stage-local scratch, retaining borrowed slots and exported results."""
    @wraps(function)
    def emit_stage(cx, *args):
        borrowed = set(range(len(cx.shapes))) - cx.free
        result = function(cx, *args)
        outputs = result if isinstance(result, tuple) else (result,)
        scratch = set(range(len(cx.shapes))) - cx.free - borrowed - {tile.slot for tile in outputs}
        for slot in scratch:
            rows, width = cx.shapes[slot][2:]
            cx.release(_conv.Tile(slot, 0, rows, 0, width))
        return result

    return emit_stage


@_stage
def _operating_point(cx, net, idle, series, vmin, vmax, discharge, charge):
    op = cx.binary
    zero = op("fill", idle, 0.)
    resistive = op("greater", series, zero)
    safe = cx.select(resistive, series, 1.)
    inverse = emit_recip(cx, safe)
    floor = op("scale", idle, .5)
    cx.issue("copy_if", floor, vmin, op("greater", vmin, floor))
    lower = op("neg", charge)
    upper = op("copy", discharge)
    for bound, limit, minimum in ((lower, vmax, False), (upper, floor, True)):
        amps = op("mul", op("sub", idle, limit), inverse)
        tighter = op("greater", bound, amps) if minimum else op("greater", amps, bound)
        cx.issue("copy_if", bound, amps, op("mul", resistive, tighter))

    def watts(amps):
        return op("mul", amps, op("sub", idle, op("mul", series, amps)))

    low, high = watts(lower), watts(upper)
    power = cx.select(op("greater", low, net), low, net)
    cx.issue("copy_if", power, high, op("greater", power, high))
    invalid = op("le", idle, 0.)
    for left, right in ((vmin, idle), (idle, vmax)):
        cx.issue("add", invalid, invalid, op("greater", left, right))
    cx.issue("copy_if", invalid, zero, resistive)
    cx.issue("add", invalid, invalid, op("greater", lower, upper))
    positive = cx.select(op("lt", net, 0.), zero, net)
    negative = op("sub", net, positive)
    cx.issue("add", invalid, invalid, op("greater", power, positive))
    cx.issue("add", invalid, invalid, op("greater", negative, power))
    cx.issue("copy_if", power, zero, invalid)

    disc = op("sub", op("mul", idle, idle), op("mul", op("scale", series, 4.), power))
    valid = op("greater", disc, zero)
    delta = op("mul", cx.select(valid, disc, 0.), emit_rsqrt(cx, cx.select(valid, disc, 1.)))
    root = op("scale", op("add", idle, delta), .5)
    current = emit_div(cx, power, cx.select(op("greater", root, zero), root, 1.))
    alternate = op("mul", op("sub", idle, delta), op("scale", inverse, .5))
    cx.issue("copy_if", current, alternate, op("lt", idle, 0.))
    for endpoint, bound in ((low, lower), (high, upper)):
        difference = op("abs", op("sub", power, endpoint))
        cx.issue("copy_if", current, bound, op("le", difference, 0.))
    cx.issue("copy_if", current, zero, op("le", op("abs", power), 0.))
    return power, current


@_stage
def _allocate(cx, groups, request, draw, regen, unmet, power):
    op = cx.binary
    zero = op("fill", unmet, 0.)
    short = op("greater", unmet, zero)
    surplus = op("lt", unmet, 0.)
    excess = cx.select(short, draw, regen)
    budget = cx.select(short, op("add", regen, power), op("sub", draw, power))
    inverse = emit_recip(cx, cx.select(op("greater", excess, zero), excess, 1.))
    actual = op("fill", request, 0.)
    for group, members in enumerate(groups):
        for drive in members:
            demand = request.rows(drive, 1)
            dst = actual.rows(drive, 1)
            negative = op("lt", demand, 0.)
            limited = cx.select(negative, surplus.rows(group, 1), short.rows(group, 1))
            share = op("mul", demand, inverse.rows(group, 1))
            cx.issue("mul", share, share, budget.rows(group, 1))
            cx.issue("copy", dst, demand)
            cx.issue("copy_if", dst, share, limited)
            cx.release(negative)
            cx.release(limited)
            cx.release(share)
    return actual


@_stage
def _history(cx, previous, branch, current, dt, tau):
    op = cx.binary
    exponent = op("neg", emit_div(cx, dt, tau))
    decay = emit_exp(cx, exponent)
    change = op("offset", decay, -1.)
    small = op("ge", exponent, -.25)
    arg = cx.select(small, exponent, 0.)
    polynomial = op("fill", arg, 1 / 5040)
    for coefficient in (1 / 720, 1 / 120, 1 / 24, 1 / 6, .5, 1.):
        cx.issue("mul", polynomial, polynomial, arg)
        cx.issue("offset", polynomial, polynomial, coefficient)
    cx.issue("mul", polynomial, polynomial, arg)
    cx.issue("copy_if", change, polynomial, small)
    history = op("sub", op("mul", previous, decay), op("mul", op("mul", branch, current), change))
    cx.issue("copy_if", history, previous, op("le", dt, 0.))
    return history


@_stage
def emit(cx, groups, request, previous, dt, source, series, branch, tau, vmin, vmax, discharge, charge):
    """Borrow resident input tiles; return nine owned tiles in binding order."""
    op = cx.binary
    draw, regen = _requests(cx, request, groups)
    net = op("sub", draw, regen)
    idle = op("sub", source, previous)
    power, current = _operating_point(cx, net, idle, series, vmin, vmax, discharge, charge)
    voltage = op("sub", idle, op("mul", series, current))
    unmet = op("sub", net, power)
    actual = _allocate(cx, groups, request, draw, regen, unmet, power)
    leakage = emit_div(cx, previous, branch)
    loss = op("add", op("mul", series, op("mul", current, current)), op("mul", previous, leakage))
    stored = op("mul", previous, op("sub", current, leakage))
    history = _history(cx, previous, branch, current, dt, tau)
    return actual, power, voltage, current, op("mul", source, current), loss, stored, unmet, history


def build(m=None, G=1, *, group_slots, nu=None):
    """Specialize the drive wiring, never the circuit parameters or load."""
    if nu is None:
        if m is None:
            raise ValueError("provide nu or a model with nu")
        nu = m.nu
    slots = np.asarray(group_slots)
    if (nu < 1 or slots.ndim != 2 or not len(slots) or slots.dtype.kind not in 'iu'
            or np.any(slots < -1) or np.any(slots >= nu)):
        raise ValueError("expected groups of drive indices or -1")
    members = slots[slots >= 0]
    if np.unique(members).size != members.size:
        raise ValueError("duplicate drive")
    groups = tuple(tuple(int(index) for index in row if index >= 0) for row in slots)
    if m is not None:
        return m.cache((__name__, G, nu, groups), lambda: build(G=G, nu=nu, group_slots=slots))
    cx = _conv.Context(G)
    sizes = (nu,) + (len(groups),) * (len(BINDING.reads) - 1)
    inputs = tuple(cx.temp(size, 1) for size in sizes)
    outputs = tuple(tile.slot for tile in emit(cx, groups, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    physical = tuple((128, G, size) for size in sizes)
    cx.instructions["DMA"] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(request, previous, dt, source, series, branch, tau, vmin, vmax, discharge, charge):
        tiles = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (request, previous, dt, source, series, branch, tau, vmin, vmax, discharge, charge)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=tiles[index].reshape(physical[index]), src=field)
        _conv.execute_ops(tiles, ops)
        result = []
        for index, slot in enumerate(outputs):
            out = nl.ndarray(physical[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[slot].reshape(physical[index]))
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, physical)
