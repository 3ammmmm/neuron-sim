"""Standalone per-drive overload reserve, with budget committed in place in SBUF."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "drive_overload_budget",
    ("budget", "requested_current", "dt", "rated_current", "peak_current", "capacity", "recovery",
     "torque_constant", "selected", "enabled", "reset"),
    ("current_limit", "current", "actuator_force", "budget", "limited"),
)
_Data = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def bind(budget, requested_current, dt, rated_current, peak_current, capacity, recovery, torque_constant,
         *, selected=True, enabled=True, reset=False):
    """Pack valid inputs as broadcast views; row controls vary at launch time."""
    budget, requested_current = map(np.asarray, (budget, requested_current))
    shape = budget.shape
    if budget.ndim != 2 or requested_current.shape != shape:
        raise ValueError("expected matching (nenv, nu) arrays")
    if budget.dtype != np.float32 or requested_current.dtype != np.float32:
        raise TypeError("budget and requested_current must be float32")

    def field(value, *, row=False, mask=False):
        array = np.asarray(value, dtype=None if mask else np.float32)
        if mask and array.dtype != np.bool_:
            raise TypeError("expected boolean mask")
        if row:
            array = np.broadcast_to(array, shape[:1])[:, None]
        return np.broadcast_to(array, shape)

    return _Data(shape[0], np.float32, budget, requested_current, field(dt, row=True), field(rated_current),
                 field(peak_current), field(capacity), field(recovery), field(torque_constant),
                 field(selected, row=True, mask=True), field(enabled, mask=True), field(reset, row=True, mask=True),
                 np.empty_like(budget), np.empty_like(budget), np.empty_like(budget), np.empty(shape, bool))


def _sustainable(cx, start, dt, rated, rated_sq):
    zero = cx.binary("fill", dt, 0.)
    positive = cx.binary("greater", dt, zero)
    cx.release(zero)
    safe_dt = cx.select(positive, dt, 1.)
    allowance = emit_div(cx, start, safe_dt)
    cx.release(safe_dt)
    total = cx.binary("add", rated_sq, allowance)
    cx.release(allowance)
    finite = cx.binary("lt", total, float("inf"))
    nonzero = cx.binary("greater", total, rated_sq)
    ordinary = cx.binary("mul", finite, nonzero)
    cx.release(finite)
    safe = cx.select(ordinary, total, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue("mul", total, total, inverse)
    cx.release(inverse)
    cx.release(ordinary)
    root = cx.select(nonzero, total, rated)
    cx.release(nonzero)
    cx.release(total)
    result = cx.select(positive, root, float("inf"))
    cx.release(positive)
    cx.release(root)
    return result


def emit(cx):
    fields = cx.fields
    budget, request, dt, rated, peak, capacity, recovery, torque, selected, enabled, reset = (
        fields[name] for name in BINDING.reads)
    limit, current, force, _, limited = (fields[name] for name in BINDING.writes)
    active = cx.binary("mul", selected, enabled)
    restart = cx.binary("mul", active, reset)
    advance = cx.binary("sub", active, restart)
    start = cx.select(advance, budget, 0.)
    command = cx.select(advance, request, 0.)
    rated_sq = cx.binary("mul", rated, rated)
    sustainable = _sustainable(cx, start, dt, rated, rated_sq)
    above_peak = cx.binary("greater", sustainable, peak)
    cx.issue("copy", limit, sustainable)
    cx.issue("copy_if", limit, peak, above_peak)
    cx.release(above_peak)
    magnitude = cx.binary("abs", command)
    cx.issue("greater", limited, magnitude, limit)
    cx.release(magnitude)
    negative = cx.binary("signbit", command)
    reverse = cx.binary("neg", limit)
    clipped = cx.select(negative, reverse, limit)
    cx.release(negative)
    cx.release(reverse)
    actual = cx.select(limited, clipped, command)
    cx.release(clipped)
    cx.release(command)
    cx.issue("copy", current, request)
    cx.issue("copy_if", current, actual, active)
    cx.issue("mul", force, current, torque)

    excess = cx.binary("mul", actual, actual)
    cx.issue("sub", excess, excess, rated_sq)
    cx.release(rated_sq)
    cooling = cx.binary("lt", excess, 0.)
    restored = cx.binary("mul", recovery, excess)
    cx.issue("copy_if", excess, restored, cooling)
    cx.release(restored)
    cx.release(cooling)
    cx.issue("mul", excess, dt, excess)
    cx.issue("sub", start, start, excess)
    cx.release(excess)
    magnitude = cx.binary("abs", actual)
    cx.release(actual)
    above_rating = cx.binary("greater", magnitude, rated)
    below_bound = cx.binary("greater", sustainable, magnitude)
    cx.release(magnitude)
    cx.release(sustainable)
    keep_balance = cx.select(above_rating, below_bound, 1.)
    cx.release(above_rating)
    cx.release(below_bound)
    remaining = cx.select(keep_balance, start, 0.)
    cx.release(keep_balance)
    cx.release(start)
    zero = cx.binary("fill", remaining, 0.)
    low = cx.binary("lt", remaining, 0.)
    high = cx.binary("greater", remaining, capacity)
    cx.issue("copy_if", remaining, zero, low)
    cx.issue("copy_if", remaining, capacity, high)
    cx.issue("copy_if", budget, remaining, advance)
    cx.issue("copy_if", budget, capacity, restart)
    cx.issue("copy_if", limit, zero, restart)
    bypass = cx.binary("lt", active, 1.)
    infinity = cx.binary("fill", limit, float("inf"))
    cx.issue("copy_if", limit, infinity, bypass)
    for tile in (active, restart, advance, remaining, zero, low, high, bypass, infinity):
        cx.release(tile)


def build(m, G=1) -> _conv.Kernel:
    """Only the number of drives is static (model.nu or an integer)."""
    nu = m if isinstance(m, int) else m.nu
    if nu < 1:
        raise ValueError("expected at least one drive")
    cx = _conv.Context(G)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        cx.fields[name] = cx.temp(1, nu)
    emit(cx)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(budget, requested_current, dt, rated_current, peak_current, capacity, recovery, torque_constant,
               selected, enabled, reset):
        inputs = (budget, requested_current, dt, rated_current, peak_current, capacity, recovery, torque_constant,
                  selected, enabled, reset)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=result[index], src=slots[outputs[index]])
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)])
