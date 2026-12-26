# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: return batched primalSearchBracket indices; select and copy resident LSPoint records.
"""Replace one endpoint of an active, ordered bracket after the trial evaluation."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="ls_replace_endpoint",
    summary="Replacement of one endpoint of an ordered line-search bracket after a trial evaluation.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_ls_replace_endpoint', ('pl', 'pr', 'pnew'), ('replace_left', 'next_pl', 'next_pr'))


def emit(cx, pl, pr, pnew):
    """Borrow (alpha, cost, deriv_0, deriv_1) rows; return an owned mask and two owned records."""
    replace_left = cx.binary('lt', pnew.rows(2, 1), 0.)
    next_pl, next_pr = cx.temp(4, 1), cx.temp(4, 1)
    cx.issue('copy', next_pl, pl)
    cx.issue('copy', next_pr, pnew)
    for field in range(4):
        cx.issue('copy_if', next_pl.rows(field, 1), pnew.rows(field, 1), replace_left)
        cx.issue('copy_if', next_pr.rows(field, 1), pr.rows(field, 1), replace_left)
    return replace_left, next_pl, next_pr


def build(m=None, G=1):
    """Standalone tensor ports; no solver state or stopping policy."""
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    inputs = [cx.temp(4, 1) for _ in BINDING.reads]
    results = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(results)

    @nki.jit
    def kernel(pl, pr, pnew):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((pl, pr, pnew)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in results]
        for index, slot in enumerate(results):
            nisa.dma_copy(dst=outputs[index], src=slots[slot])
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)])
