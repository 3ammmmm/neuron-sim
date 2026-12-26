# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched mass solve and padded Jv. fuse selection, sparse solve and row product.
"""First CG search inputs from the two evaluated starts, without taking a step."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.cg import cg_first_direction as _cg_first_direction, cg_start_select as _cg_start_select
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch import linesearch_row_rate as _linesearch_row_rate
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.types import Binding

BINDING = Binding('_cg_first_search_input', (*_cg_start_select.BINDING.reads, 'grad_warm', 'grad_smooth',
                                            'qLD', 'qLDiagInv', 'efc_J', 'efc_active'),
                  ('qacc', 'grad', 'search', 'Jv'))


def emit(cx, qacc_warmstart, qacc_smooth, cost_warmstart, cost_smooth, grad_warm, grad_smooth,
         qLD, qLDiagInv, efc_J, efc_active):
    """Borrow evaluated candidates and factors; return four caller-owned tiles. Ties keep warm."""
    qacc = _cg_start_select.emit(cx, qacc_warmstart, qacc_smooth, cost_warmstart, cost_smooth)
    use_smooth = cx.binary('greater', cost_warmstart, cost_smooth)
    grad, search = _cg_first_direction.emit(cx, grad_smooth, grad_warm, use_smooth, qLD, qLDiagInv)
    cx.release(use_smooth)
    return qacc, grad, search, _linesearch_row_rate.emit(cx, efc_J, efc_active, search)


def execute_ops(slots, ops):
    _cg_first_direction.execute_ops(slots, ops, _matvec.execute_ops)


def build(m, G=1):
    rows = make_constraint_layout(m).nefc_max
    if not rows or not m.nv:
        raise ValueError('standalone measurement requires nonempty row and DOF ports')
    cx = _conv.Context(G)
    cx.model = m
    inputs = [cx.temp(size, 1) for size in (m.nv, m.nv, 1, 1, m.nv, m.nv, m.nC, m.nv)]
    inputs.extend((cx.temp(rows, m.nv), cx.temp(rows, 1, nl.int32)))
    destinations = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(qacc_warmstart, qacc_smooth, cost_warmstart, cost_smooth, grad_warm, grad_smooth,
               qLD, qLDiagInv, efc_J, efc_active):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((qacc_warmstart, qacc_smooth, cost_warmstart, cost_smooth, grad_warm,
                                        grad_smooth, qLD, qLDiagInv, efc_J, efc_active)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in destinations:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    cx.instructions['DMA'] += len(inputs) + len(destinations)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 9 + (np.int32,))
