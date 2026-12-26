"""Snapshot the caller's returned acceleration for the next constraint solve."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="warmstart_writeback",
    summary="Snapshot the caller's returned acceleration for the next constraint solve.",
    reference=(),
    kernel=("build", "BINDING", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('warmstart_writeback', ('qacc',), ('qacc_warmstart',))


def emit(cx, qacc, qacc_warmstart):
    cx.issue('copy', qacc_warmstart, qacc)


def build(m, G=1):
    def make():
        cx = _conv.Context(G)
        source, dest = cx.temp(m.nv, 1), cx.temp(m.nv, 1)
        emit(cx, source, dest)
        shape, ops = cx.shapes[source.slot], tuple(cx.ops)
        cx.instructions['DMA'] += 2

        @nki.jit
        def writeback(qacc):
            incoming = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
            snapshot = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=incoming, src=qacc)
            _conv.execute_ops((incoming, snapshot), ops)
            result = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=snapshot)
            return result

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G,
                            cx.instructions, cx.peak, writeback, (shape,))

    return m.cache((__name__, G), make)


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
