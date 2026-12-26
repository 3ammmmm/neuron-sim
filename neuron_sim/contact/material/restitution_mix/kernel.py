"""Standalone float32 NKI implementation of the experimental restitution mix rules."""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding("restitution_mix", ("restitution1", "restitution2", "valid"), ("restitution",))
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class MixSpec:
    """Static configuration only; neither material is a model constant."""

    nslot: int
    rule: str

    def __post_init__(self):
        if self.rule not in ("min", "max", "mean", "product"):
            raise ValueError(f"Unknown restitution mix rule: {self.rule!r}")


def bind(restitution1, restitution2, valid):
    """Expose independent broadcast views to Kernel.batches without mixing."""
    if valid.ndim != 2 or valid.dtype != np.bool_:
        raise TypeError("valid must be a boolean (nenv, nslot) array")
    if restitution1.dtype != np.float32 or restitution2.dtype != np.float32:
        raise TypeError("kernel simulation requires float32 materials")
    return _Data(valid.shape[0], np.float32, np.broadcast_to(restitution1, valid.shape),
                 np.broadcast_to(restitution2, valid.shape), valid, np.empty(valid.shape, np.float32))


def emit(cx, model):
    valid = cx.fields["valid"]
    left = cx.select(valid, cx.fields["restitution1"], 0.)
    right = cx.select(valid, cx.fields["restitution2"], 0.)
    output = cx.fields["restitution"]
    if model.rule in ("min", "max"):
        greater = cx.binary("greater", left, right)
        low, high = (left, right) if model.rule == "min" else (right, left)
        cx.issue("copy", output, low)
        cx.issue("copy_if", output, high, greater)
        cx.release(greater)
    elif model.rule == "mean":
        cx.issue("add", output, left, right)
        cx.issue("scale", output, output, 0.5)
    else:
        cx.issue("mul", output, left, right)
    cx.release(left)
    cx.release(right)


def build(m: MixSpec, G=1) -> _conv.Kernel:
    if m.nslot <= 0:
        raise ValueError("a physical mix tile requires at least one slot")
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(1, m.nslot, nl.int32 if name == "valid" else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = 4

    @nki.jit
    def kernel(restitution1, restitution2, valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=restitution1)
        nisa.dma_copy(dst=slots[1], src=restitution2)
        nisa.dma_copy(dst=slots[2], src=valid)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[3], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[3])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:3], input_dtypes=(np.float32, np.float32, np.int32))


def restitution_mix(restitution1, restitution2, valid, rule):
    data = bind(restitution1, restitution2, valid)
    model = MixSpec(valid.shape[1], rule)
    if not valid.size:
        return data.restitution
    return build(model).simulate(data).restitution
