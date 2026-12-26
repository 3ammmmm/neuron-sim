"""Resident second-order observation filter with per-sample decimation."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding("observation_decimator",
                  ("obs", "coeff", "period", "sample_valid", "history", "phase", "emit_phase", "active", "reset"),
                  ("history", "phase", "value", "valid"))


def _integer(cx, op, dst, left, right):
    shift = isinstance(right, int)
    cx.ops.append((op, dst.ref(), left.ref(), right if shift else right.ref()))
    cx.instructions["Vector" if shift else "GpSimd"] += 1


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op in ("shl", "shr"):
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.left_shift if op == "shl" else nl.right_shift, operand0=right,
                               engine=nisa.vector_engine)
        elif op in ("iadd", "isub", "ige", "ieq"):
            if op in ("iadd", "isub"):
                func = nl.add if op == "iadd" else nl.subtract
            else:
                func = nl.greater_equal if op == "ige" else nl.equal
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=func, engine=nisa.engine.gpsimd)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _advance(cx, phase, period, target, take, valid, one):
    """Binary long division: compare before shifting the divisor to avoid overflow."""
    current, shifted, diff, match = (cx.temp(*phase.shape, nl.int32) for _ in range(4))
    _integer(cx, "shr", current, phase, 0)
    for bit in range(30, -1, -1):
        _integer(cx, "shr", shifted, current, bit)
        _integer(cx, "ige", match, shifted, period)
        _integer(cx, "shl", shifted, period, bit)
        _integer(cx, "isub", diff, current, shifted)
        cx.issue("copy_if", current, diff, match)
    _integer(cx, "ieq", match, current, target)
    cx.issue("mul", valid, match, take)
    _integer(cx, "iadd", shifted, current, one)
    _integer(cx, "ieq", match, shifted, period)
    cx.issue("fill", diff, diff, 0)
    cx.issue("copy_if", shifted, diff, match)
    cx.issue("copy_if", phase, shifted, take)
    for tile in (current, shifted, diff, match):
        cx.release(tile)


def emit(cx):
    obs, coeff, period, sample, history, phase, target, active, reset = (cx.fields[name] for name in BINDING.reads)
    value, valid = cx.fields["value"], cx.fields["valid"]
    take, clear, one = (cx.temp(*obs.shape, nl.int32) for _ in range(3))
    cx.issue("fill", one, one, 1)
    cx.issue("mul_rows", take, sample, active)
    cx.issue("mul_rows", clear, one, reset)
    state = cx.temp(*history.shape)
    cx.issue("copy", state, history)
    cx.issue("fill", value, value, 0.)
    for column in range(4):
        cx.issue("copy_if", state.cols(column), value, clear)
    clock = cx.temp(*obs.shape, nl.int32)
    _integer(cx, "shr", clock, phase, 0)
    cx.issue("fill", valid, valid, 0)
    cx.issue("copy_if", clock, valid, clear)
    cx.release(clear)
    _advance(cx, clock, period, target, take, valid, one)
    cx.release(one)

    filtered = cx.binary("mul", obs, coeff.cols(0))
    for column in range(4):
        term = cx.binary("mul", state.cols(column), coeff.cols(column + 1))
        cx.issue("add" if column < 2 else "sub", filtered, filtered, term)
        cx.release(term)
    cx.issue("copy_if", value, filtered, valid)
    for column, source in ((3, state.cols(2)), (2, filtered), (1, state.cols(0)), (0, obs)):
        cx.issue("copy_if", state.cols(column), source, take)
    cx.release(filtered)
    cx.release(take)
    cx.fields.update(history=state, phase=clock)


def build(m=None, G=1, *, channels=None):
    """Use expanded per-environment fields and nonnegative int32 counters."""
    if channels is None and m is not None:
        channels = m.nsensordata
    if type(channels) is not int or channels < 1:
        raise ValueError("channels must be a positive integer")
    if m is not None:
        return m.cache((__name__, G, channels), lambda: build(G=G, channels=channels))
    cx = _conv.Context(G)
    for name in (*BINDING.reads, "value", "valid"):
        rows = 1 if name in ("active", "reset") else channels
        width = {"coeff": 5, "history": 4}.get(name, 1)
        dtype = nl.float32 if name in ("obs", "coeff", "history", "value") else nl.int32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions["DMA"] += count + len(outputs)

    @nki.jit
    def kernel(obs, coeff, period, sample_valid, history, phase, emit_phase, active, reset):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (obs, coeff, period, sample_valid, history, phase, emit_phase, active, reset)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm) for index in outputs]
        for position, index in enumerate(outputs):
            nisa.dma_copy(dst=result[position], src=slots[index])
        return tuple(result)

    dtypes = tuple(np.float32 if dtype == nl.float32 else np.int32 for dtype in types[:count])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], dtypes)
