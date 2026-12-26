# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batch axis and fixed masked iterations.
"""Select a line search result from resident endpoint tiles."""
# Shifted costs ported from MuJoCo 4.1.0 src/engine/engine_solver.c (PrimalPrepare, PrimalEval, PrimalSearch).

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="linesearch_selected_result",
    summary="Select the accepted line search step and cost change from resident endpoint tiles.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_linesearch_selected_result', ('lo_alpha', 'lo_cost', 'hi_alpha', 'hi_cost'),
                  ('accepted', 'alpha', 'delta_cost'))


def emit(cx, lo_alpha, lo_cost, hi_alpha, hi_cost):
    """Borrow four float32 scalars; return owned int32 acceptance and float32 result tiles."""
    for tile in (lo_alpha, lo_cost, hi_alpha, hi_cost):
        if tile.shape != (1, 1) or cx.dtypes[tile.slot] != nl.float32:
            raise ValueError('expected scalar float32 endpoint tiles')
    use_lo = cx.binary('greater', hi_cost, lo_cost)
    best_cost = cx.select(use_lo, lo_cost, hi_cost)
    best_alpha = cx.select(use_lo, lo_alpha, hi_alpha)
    cx.release(use_lo)
    accepted = cx.temp(1, 1, nl.int32)
    cx.issue('lt', accepted, best_cost, 0)
    alpha = cx.select(accepted, best_alpha, 0)
    cx.release(best_alpha)
    delta_cost = cx.select(accepted, best_cost, 0)
    cx.release(best_cost)
    return accepted, alpha, delta_cost


def build(m, G=1):
    """Wrap the resident emitter with DMA for standalone verification."""
    cx = _conv.Context(G)
    inputs = tuple(cx.temp(1, 1) for _ in BINDING.reads)
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(lo_alpha, lo_cost, hi_alpha, hi_cost):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((lo_alpha, lo_cost, hi_alpha, hi_cost)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)])
