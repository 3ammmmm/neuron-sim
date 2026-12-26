# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
# Changes: select on resident per-environment tiles.
"""CG start selection with already evaluated candidate costs (warmstart enabled)."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cg_start_select",
    summary="CG start acceleration chosen per environment from the warmstart and smooth candidates by cost.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_cg_start_select', ('qacc_warmstart', 'qacc_smooth', 'cost_warmstart', 'cost_smooth'), ('qacc',))


def emit(cx, qacc_warmstart, qacc_smooth, cost_warmstart, cost_smooth):
    """Borrow [nv,1] candidates and [1,1] costs. Return a caller-owned [nv,1] tile."""
    if qacc_warmstart.shape != qacc_smooth.shape or qacc_smooth.shape[1] != 1:
        raise ValueError('expected matching acceleration columns')
    if cost_warmstart.shape != (1, 1) or cost_smooth.shape != (1, 1):
        raise ValueError('expected scalar costs per environment')
    result = cx.temp(*qacc_smooth.shape)
    if result.shape[0]:
        # Keep the warm start only when warm cost <= smooth cost holds, as the references do:
        # a NaN on either side picks the smooth start.
        rejected = cx.binary('greater', cost_warmstart, cost_smooth)
        keep = cx.binary('le', rejected, 0.)
        for cost in (cost_warmstart, cost_smooth):
            cx.issue('le', rejected, cost, float('inf'))
            cx.issue('mul', keep, keep, rejected)
        mask = cx.binary('le', keep, 0.)
        cx.release(keep)
        cx.release(rejected)
        cx.issue('copy', result, qacc_warmstart)
        cx.ops.append(('cg_copy_if', result.ref(), qacc_smooth.ref(), mask.ref()))
        cx.instructions['Vector'] += 1
        cx.release(mask)
    return result


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dest, left, right in ops:
        if op == 'cg_copy_if':
            result = _conv._view(slots, dest)
            predicate = _conv._view(slots, right).view(nl.uint32).broadcast(2, result.shape[2])
            nisa.tensor_copy_predicated(dst=result, src=_conv._view(slots, left), predicate=predicate)
        else:
            lower(slots, ((op, dest, left, right),))


def build(m, G=1):
    cx = _conv.Context(G)
    args = [cx.temp(rows, 1) for rows in (m.nv, m.nv, 1, 1)]
    result = emit(cx, *args).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += 5

    @nki.jit
    def kernel(qacc_warmstart, qacc_smooth, cost_warmstart, cost_smooth):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((qacc_warmstart, qacc_smooth, cost_warmstart, cost_smooth)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        qacc = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=qacc, src=slots[result])
        return qacc

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.peak, kernel, shapes[:4])
