"""Runtime action limits and two frames of executed control history."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding(
    "action_slew_profile",
    ("ctrl", "dt", "history", "previous_dt", "ctrlrange", "max_rate", "max_accel", "active", "reset", "held"),
    ("ctrl", "flags", "history", "previous_dt"),
)
_Data = make_data_class((*BINDING.reads, "flags"))
_INTEGER_PORTS = ("active", "reset", "held")


def bind(ctrl, dt, history, previous_dt, ctrlrange, max_rate, max_accel, *, active=None, reset_ids=()):
    """Pack an action-slew frame without computing limits or advancing state.

    It refuses what the reference ``run`` refuses, in the same words: a command that is not a 2-D frame,
    history that does not match it, unordered or unreachable bounds, negative or NaN rate and acceleration
    limits, an active ``dt`` that is not finite and positive, a ``previous_dt`` (after reset) that is not
    finite and nonnegative. Commands must be float32 here.

    An active row whose command, or whose history after its reset, is not finite is held like a paused row,
    as in the reference: its latest action, history and ``previous_dt`` pass through and every flag of the
    row is ``HELD`` (8). Only that row is affected; the rest of the batch runs. ``held`` is the per-environment
    port that carries those rows (active and not finite).
    """
    ctrl, history = np.asarray(ctrl), np.asarray(history)
    if (
        ctrl.ndim != 2
        or ctrl.dtype != np.float32
        or history.dtype != np.float32
        or history.shape != (ctrl.shape[0], 2, ctrl.shape[1])
    ):
        raise ValueError("expected float32 commands and two matching history frames")
    nenv, nu = ctrl.shape
    dt, previous_dt, bounds = (np.asarray(value, np.float32) for value in (dt, previous_dt, ctrlrange))
    if dt.shape != (nenv,) or previous_dt.shape != (nenv,):
        raise ValueError("dt and previous_dt must be per-environment vectors")
    active = np.ones(nenv, bool) if active is None else np.asarray(active)
    if active.shape != (nenv,) or active.dtype != np.bool_:
        raise ValueError("active must be a boolean vector per batch")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("reset_ids must be a one-dimensional integer sequence")
    reset = np.zeros(nenv, bool)
    for index in ids:
        if not 0 <= index < nenv:
            raise IndexError("reset_ids outside batch")
        reset[index] = True
    if (
        bounds.shape != (nu, 2)
        or not np.all(bounds[:, 0] <= bounds[:, 1])
        or np.any(bounds[:, 0] == np.inf)
        or np.any(bounds[:, 1] == -np.inf)
    ):
        raise ValueError("ctrlrange must contain ordered bounds per actuator")
    limits = [np.asarray(value, np.float32) for value in (max_rate, max_accel)]
    try:
        limits = [np.broadcast_to(value, ctrl.shape) for value in limits]
    except ValueError:
        raise ValueError("rate and acceleration limits must broadcast to (nenv, nu)") from None
    if not all(np.all(value >= 0) for value in limits):
        raise ValueError("rate and acceleration limits must be nonnegative")
    prior = np.where(reset, np.float32(0), previous_dt)
    elapsed = dt[active]
    if not np.all(np.isfinite(elapsed) & (elapsed > 0)) or not np.all(np.isfinite(prior) & (prior >= 0)):
        raise ValueError("active dt must be positive and previous_dt nonnegative, both finite")
    finite = np.isfinite(ctrl).all(axis=1) & (reset | np.isfinite(history).all(axis=(1, 2)))
    held = active & ~finite
    active = active & finite
    rate, accel = limits
    return _Data(
        nenv,
        np.float32,
        ctrl,
        dt,
        history,
        previous_dt,
        np.broadcast_to(bounds, (nenv, nu, 2)),
        rate,
        accel,
        active,
        reset,
        held,
        np.empty(ctrl.shape, np.uint8),
    )


def _project(cx, value, lower, upper, bits, weight):
    below = cx.binary("greater", lower, value)
    above = cx.binary("greater", value, upper)
    result = cx.select(below, lower, value)
    cx.issue("copy_if", result, upper, above)
    cx.issue("add", below, below, above)
    if weight != 1:
        cx.issue("scale", below, below, weight)
    cx.issue("add", bits, bits, below)
    cx.release(below)
    cx.release(above)
    return result


def emit(cx, nu):
    fields = cx.fields
    prior = cx.binary("copy", fields["previous_dt"])
    zero = cx.binary("fill", prior, 0.0)
    cx.issue("copy_if", prior, zero, fields["reset"])
    interval = fields["next_previous_dt"]
    cx.issue("copy", interval, prior)
    cx.issue("copy_if", interval, fields["dt"], fields["active"])
    if not nu:
        cx.release(prior)
        cx.release(zero)
        return

    moving = cx.binary("greater", prior, zero)
    inverse = prim_recip.emit_recip_or(cx, prior, moving, 0.0)
    for tile in (prior, moving, zero):
        cx.release(tile)
    elapsed = cx.select(fields["active"], fields["dt"], 1.0)
    ones = cx.temp(nu, 1)
    cx.issue("fill", ones, ones, 1.0)
    active = cx.binary("mul_rows", ones, fields["active"])
    reset = cx.binary("mul_rows", ones, fields["reset"])
    held = cx.binary("mul_rows", ones, fields["held"])
    cx.release(ones)
    cx.issue("scale", held, held, 8.0)
    bits = cx.binary("fill", active, 0.0)
    records = fields["next_history"]
    old, last = records.rows(0, nu), records.rows(nu, nu)
    cx.issue("copy", records, fields["history"])
    for frame in (old, last):
        cx.issue("copy_if", frame, bits, reset)
    cx.release(reset)
    velocity = cx.binary("sub", last, old)
    cx.issue("mul_rows", velocity, velocity, inverse)
    cx.release(inverse)
    change = cx.binary("mul_rows", fields["max_accel"], elapsed)
    lower = cx.binary("sub", velocity, change)
    upper = cx.binary("add", velocity, change)
    cx.release(velocity)
    cx.release(change)
    for edge in (lower, upper):
        cx.issue("mul_rows", edge, edge, elapsed)
        cx.issue("add", edge, last, edge)
    command = cx.select(active, fields["ctrl"], 0.0)
    smooth = _project(cx, command, lower, upper, bits, 4.0)
    cx.release(command)
    travel = cx.binary("mul_rows", fields["max_rate"], elapsed)
    cx.release(elapsed)
    cx.issue("sub", lower, last, travel)
    cx.issue("add", upper, last, travel)
    cx.release(travel)
    limited = _project(cx, smooth, lower, upper, bits, 2.0)
    for tile in (smooth, lower, upper):
        cx.release(tile)
    bounds = fields["ctrlrange"]
    executed = _project(cx, limited, bounds.cols(0), bounds.cols(1), bits, 1.0)
    cx.issue("mul", bits, bits, active)
    # A held row (active, not finite) reports HELD = 8 on every channel; bind makes held and active disjoint.
    cx.issue("add", bits, bits, held)
    cx.release(held)
    cx.issue("copy", fields["next_flags"], bits)
    cx.issue("copy_if", old, last, active)
    cx.issue("copy_if", last, executed, active)
    cx.issue("copy", fields["next_ctrl"], last)
    for tile in (active, limited, executed, bits):
        cx.release(tile)


def build(m, G=1) -> _conv.Kernel:
    """Specialize only on the model's nu (or a channel count) and G."""
    nu = getattr(m, "nu", m)
    if not isinstance(nu, (int, np.integer)) or nu < 0:
        raise ValueError("expected a nonnegative channel count")
    nu = int(nu)
    cx = _conv.Context(G)
    action, scalar, history = (nu, 1), (1, 1), (2 * nu, 1)
    # ``held`` only feeds the flags, so a model without channels does not read it.
    sizes = (action, scalar, history, scalar, (nu, 2), action, action, scalar, scalar, scalar if nu else (0, 1))
    reads = tuple(name for name, size in zip(BINDING.reads, sizes, strict=True) if size[0])
    writes = BINDING.writes if nu else ("previous_dt",)
    for name, size in zip(BINDING.reads, sizes, strict=True):
        if name in reads:
            cx.fields[name] = cx.temp(*size, nl.int32 if name in _INTEGER_PORTS else nl.float32)
    for name in writes:
        cx.fields["next_" + name] = cx.temp(*action, nl.int32) if name == "flags" else cx.temp(*cx.fields[name].shape)
    count = len(reads)
    end = count + len(writes)
    cx.instructions["DMA"] = end
    emit(cx, nu)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}")
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    def launch(inputs):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(count, end)]
        for index in range(count, end):
            nisa.dma_copy(dst=outputs[index - count], src=slots[index])
        return outputs

    @nki.jit
    def kernel(ctrl, dt, history, previous_dt, ctrlrange, max_rate, max_accel, active, reset, held):
        outputs = launch((ctrl, dt, history, previous_dt, ctrlrange, max_rate, max_accel, active, reset, held))
        return outputs[0], outputs[1], outputs[2], outputs[3]

    @nki.jit
    def intervals(dt, previous_dt, active, reset):
        return launch((dt, previous_dt, active, reset))[0]

    physical = tuple(np.int32 if name in _INTEGER_PORTS else np.float32 for name in reads)
    return _conv.Kernel(
        BINDING.segment,
        BINDING.reads,
        BINDING.writes,
        G,
        cx.instructions,
        cx.slot_bytes,
        kernel if nu else intervals,
        shapes[:count],
        physical,
        reads,
        writes,
    )
