"""One-frame NKI ring buffer with per-environment actuator calibration."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding("action_delay_batch",
                  ("ctrl", "queue", "cursor", "delay", "gain", "bias", "lower", "upper", "disabled", "reset"),
                  ("effective", "queue", "cursor", "bad"))


def emit(cx, capacity, advance=True):
    fields = cx.fields
    queue, cursor = fields["queue"], fields["cursor"]
    output, bad = fields["effective"], fields["bad"]
    width = output.shape[1]

    def extra(op, dst, src, operand=None):
        cx.ops.append((op, dst.ref(), src.ref(), operand))
        cx.instructions["GpSimd" if op in ("increment", "difference") else "Vector"] += 1

    extra("clear", cursor, fields["reset"])
    extra("clear", queue, fields["reset"])
    cx.issue("fill", output, output, 0.)
    if not advance:
        cx.issue("fill", bad, bad, 0)
        return

    read = cx.temp(1, 1, nl.int32)
    mask = cx.temp(1, 1)
    extra("difference", read, cursor, fields["delay"].ref())
    cx.issue("lt", mask, read, 0)
    wrapped = cx.temp(1, 1, nl.int32)
    extra("increment", wrapped, read, capacity)
    cx.issue("copy_if", read, wrapped, mask)
    cx.release(wrapped)
    lanes = cx.temp(1, width)
    for index in range(capacity):
        row = queue.rows(index, 1)
        extra("equal", mask, cursor, index)
        extra("spread", lanes, mask)
        cx.issue("copy_if", row, fields["ctrl"], lanes)
        extra("equal", mask, read, index)
        extra("spread", lanes, mask)
        cx.issue("copy_if", output, row, lanes)
    cx.release(read)
    extra("increment", cursor, cursor, 1)
    extra("equal", mask, cursor, capacity)
    extra("clear", cursor, mask)
    cx.issue("mul", output, output, fields["gain"])
    cx.issue("add", output, output, fields["bias"])
    cx.issue("greater", lanes, fields["lower"], output)
    cx.issue("copy_if", output, fields["lower"], lanes)
    cx.issue("greater", lanes, output, fields["upper"])
    cx.issue("copy_if", output, fields["upper"], lanes)
    extra("clear", output, fields["disabled"])
    cx.issue("abs", lanes, output)
    cx.issue("le", lanes, lanes, 1e10)
    cx.issue("min_cols", mask, lanes)
    cx.issue("lt", bad, mask, 1.)
    extra("clear", output, bad)
    cx.release(lanes)
    cx.release(mask)


def _execute(slots, ops):
    for op, dest, source, operand in ops:
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, source)
        if op == "clear":
            pred = src.view(nl.uint32)
            if src.shape[2] != dst.shape[2]:
                pred = pred.broadcast(2, dst.shape[2])
            if src.shape[3] != dst.shape[3]:
                pred = pred.broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=0 if dst.dtype == nl.int32 else 0., predicate=pred)
        elif op == "spread":
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, dst.shape[3]), engine=nisa.vector_engine)
        elif op == "equal":
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=operand, engine=nisa.vector_engine)
        elif op == "increment":
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.add, operand0=operand, engine=nisa.gpsimd_engine)
        elif op == "difference":
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, operand), op=nl.subtract,
                               engine=nisa.gpsimd_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, source, operand),))


def build(nu, capacity, G=1, *, advance=True):
    """Specialize by physical control width and ring length, never by sampled values."""
    if nu < 1 or capacity < 1:
        raise ValueError("positive physical width and capacity required")
    cx = _conv.Context(G)
    for name in (*BINDING.reads, "effective", "bad"):
        scalar = name in ("cursor", "delay", "reset", "bad")
        cx.fields[name] = cx.temp(capacity if name == "queue" else 1, 1 if scalar else nu,
                                  nl.int32 if scalar or name == "disabled" else nl.float32)
    emit(cx, capacity, advance)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    writes = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions["DMA"] = count + len(writes)

    @nki.jit
    def kernel(ctrl, queue, cursor, delay, gain, bias, lower, upper, disabled, reset):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, arg in enumerate((ctrl, queue, cursor, delay, gain, bias, lower, upper, disabled, reset)):
            nisa.dma_copy(dst=slots[index], src=arg)
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in writes]
        for index, slot in enumerate(writes):
            nisa.dma_copy(dst=outputs[index], src=slots[slot])
        return outputs[0], outputs[1], outputs[2], outputs[3]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], tuple(np.int32 if kind == nl.int32 else np.float32
                                                     for kind in dtypes[:count]))


def action_delay_batch(ctrl, queue, cursor, delay, gain, bias, ctrlrange, *, disabled=None, reset_ids=(), launch=None):
    """Run successive frames through the same leaf, carrying both physical state outputs."""
    if ctrl.ndim not in (2, 3) or ctrl.dtype != np.float32:
        raise ValueError("expected float32 control frame or sequence")
    nenv, nu = ctrl.shape[0], ctrl.shape[-1]
    shape = (nenv, nu)
    if queue.ndim != 3 or queue.shape[::2] != shape or queue.dtype != ctrl.dtype or not queue.shape[1]:
        raise ValueError("invalid queue")
    capacity = queue.shape[1]
    for indices in (cursor, delay):
        if (indices.shape != (nenv,) or indices.dtype.kind not in "iu"
                or any(not 0 <= index < capacity for index in indices)):
            raise ValueError("invalid ring index")
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("expected integer reset ids")
    if any(not 0 <= index < nenv for index in ids):
        raise IndexError("reset outside batch")
    gain, bias, bounds = (np.asarray(value, np.float32) for value in (gain, bias, ctrlrange))
    if (gain.shape != shape or bias.shape != shape or bounds.shape != (nu, 2)
            or any(not lower <= upper for lower, upper in bounds)):
        raise ValueError("invalid calibration or limits")
    disabled = np.zeros(nu, bool) if disabled is None else np.asarray(disabled)
    if disabled.dtype != bool or disabled.shape not in ((nu,), shape):
        raise ValueError("invalid disabled mask")
    frames = ctrl[:, None, :] if ctrl.ndim == 2 else ctrl
    steps = frames.shape[1]
    effective = np.empty_like(frames)
    bad = np.empty((nenv, steps), bool)
    history = np.empty_like(queue)
    write = np.empty(nenv, np.int64)
    width = max(nu, 1)
    leaf = build(width, capacity, advance=bool(steps))
    reset = np.zeros(nenv, np.int32)
    reset[ids.astype(np.int64)] = 1
    if not nu:
        queue = np.zeros((nenv, capacity, width), np.float32)
        gain = bias = np.zeros((nenv, width), np.float32)
        bounds = np.zeros((width, 2), np.float32)
        disabled = np.ones(width, bool)
    physical = (nenv, width)
    data = SimpleNamespace(nenv=nenv, ctrl=frames[:, 0] if steps and nu else np.zeros(physical, np.float32),
                           queue=queue, cursor=cursor, delay=delay, gain=gain, bias=bias, reset=reset,
                           lower=np.broadcast_to(bounds[:, 0], physical), upper=np.broadcast_to(bounds[:, 1], physical),
                           disabled=np.broadcast_to(disabled, physical))
    for batch, initial in enumerate(leaf.batches(data)):
        start = batch * 128
        rows = min(nenv - start, 128)
        target = slice(start, start + rows)
        args = list(initial)
        for step in range(max(1, steps)):
            if step:
                args[-1] = np.zeros_like(args[-1])
                if nu:
                    args[0][:rows, 0, 0] = frames[target, step]
                    args[0][rows:, 0, 0] = frames[0, step]
            result, args[1], args[2], flags = leaf.simulate_batch(*args) if launch is None else launch(leaf, *args)
            if steps:
                effective[target, step] = result[:rows, 0, 0, :nu]
                bad[target, step] = flags[:rows, 0, 0, 0]
        history[target] = args[1][:rows, 0, :, :nu]
        write[target] = args[2][:rows, 0, 0, 0]
    return effective.reshape(ctrl.shape), history, write, bad.reshape(ctrl.shape[:-1])
