"""Record a CG exit using the caller's mode and resident per-environment status."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import flags, layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.core.contact_compact.kernel import execute_ops
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_exit_diagnostics",
    summary="Solver-not-converged flag and counter recorded at a CG exit from per-environment status.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('cg_exit_diagnostics', ('flags', 'overflow_count', 'converged', 'niter'),
                  ('flags', 'overflow_count'))


def emit(cx, model, mode, flag_word, counts, converged, niter):
    """Update borrowed diagnostic tiles in place; status tiles are read-only (int32, 0/1 mask)."""
    if mode == 'training':
        return
    if mode != 'validation':
        raise ValueError(f'unknown CG mode: {mode}')
    count = counts.cols(flags.counter_index('solver_not_converged'))
    failure = cx.temp(1, 1, nl.int32)
    candidate = cx.temp(1, 1, nl.int32)
    cx.issue('ge', failure, niter, int(model.opt.iterations))
    cx.issue('lt', candidate, converged, 1)
    cx.issue('mul', failure, failure, candidate)
    cx.issue('or_mask', candidate, flag_word, 1 << flags.bit('SOLVER_NOT_CONVERGED'))
    cx.issue('copy_if', flag_word, candidate, failure)
    cx.ops.append(('compact_add_int32', count.ref(), count.ref(), failure.ref()))
    cx.instructions['GpSimd'] += 1
    cx.release(candidate)
    cx.release(failure)


def build(model, G=1, *, mode):
    """Standalone tile wrapper; converged and niter are solver ports, not Data fields."""
    def make():
        cx = _conv.Context(G)
        width = layout._counter_count(model)
        inputs = [cx.temp(1, size, nl.int32) for size in (1, width, 1, 1)]
        emit(cx, model, mode, *inputs)
        shapes, ops = tuple(cx.shapes), tuple(cx.ops)
        read_count = 2 if mode == 'training' else 4
        cx.instructions['DMA'] += read_count + 2

        @nki.jit
        def kernel(flag_word, counts, converged, niter):
            slots = [nl.ndarray(shape, nl.int32, buffer=nl.sbuf) for shape in shapes]
            sources = (flag_word, counts, converged, niter)
            for index in range(read_count):
                nisa.dma_copy(dst=slots[index], src=sources[index])
            execute_ops(slots, ops)
            output_flags = nl.ndarray(shapes[0], nl.int32, buffer=nl.shared_hbm)
            output_counts = nl.ndarray(shapes[1], nl.int32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output_flags, src=slots[0])
            nisa.dma_copy(dst=output_counts, src=slots[1])
            return output_flags, output_counts

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                            cx.peak, kernel, shapes[:4], (np.int32,) * 4)

    return model.cache((__name__, G, mode), make)
