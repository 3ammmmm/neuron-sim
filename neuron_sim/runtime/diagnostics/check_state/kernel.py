"""Check ordered magnitude bounds without reducing across environments."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.flags import bit
from neuron_sim.runtime import conv
from neuron_sim.runtime.diagnostics.check_state.static import BINDING
from neuron_sim.types import EnableBit


def emit(cx, model, constants):
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("check_state: enableflags SLEEP (awake-DoF filtering)")
    good = None
    for name in BINDING.reads[:-1]:
        src = cx.fields[name]
        if not src.shape[1]:
            continue
        valid = cx.binary("abs", src)
        cx.issue("le", valid, valid, 1e10)
        reduced = cx.temp(1, 1)
        cx.issue("min_cols", reduced, valid)
        cx.release(valid)
        if good is None:
            good = reduced
        else:
            cx.issue("mul", good, good, reduced)
            cx.release(reduced)
    if good is not None:
        flags = cx.fields["flags"]
        flagged = cx.temp(1, 1, nl.int32)
        cx.issue("or_mask", flagged, flags, 1 << bit("BAD_STATE"))
        cx.issue("lt", good, good, 1.)
        cx.issue("copy_if", flags, flagged, good)
        cx.release(flagged)
        cx.release(good)


def _build(model, group):
    cx = conv.Context(group)
    widths = (model.nq, model.nv, model.nv, 1)
    for name, width in zip(BINDING.reads, widths, strict=True):
        cx.fields[name] = cx.temp(1, width, nl.int32 if name == "flags" else nl.float32)
    emit(cx, model, {})
    bound = cx.slot_bytes
    if bound > conv.CAPACITY:
        raise conv.CapacityError(f"{bound} bytes/partition exceeds {conv.CAPACITY}")
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] += sum(width > 0 for width in widths) + 1

    def state_tiles(qpos, qvel, qacc, flags):
        slots = [nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf) if shape[-1] else None
                 for shape, dtype in zip(shapes, dtypes, strict=True)]
        for index, field in enumerate((qpos, qvel, qacc, flags)):
            if widths[index]:
                nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[3], dtype=nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[3])
        return output

    if not model.nq and not model.nv:
        @nki.jit
        def flags_only(flags):
            return state_tiles(None, None, None, flags)

        return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                           bound, flags_only, (shapes[3],), (np.int32,), ("flags",))

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                       bound, nki.jit(state_tiles), shapes[:4], (np.float32, np.float32, np.float32, np.int32))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
