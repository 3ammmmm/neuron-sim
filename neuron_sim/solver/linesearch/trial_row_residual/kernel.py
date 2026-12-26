# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched, masked PrimalSearch rows.
"""NKI inline trial residual; the line-search start remains resident and unchanged."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('_trial_row_residual', ('Jaref', 'Jv', 'alpha', 'efc_active'), ('trial_Jaref',))


def emit(cx, Jaref, Jv, alpha, efc_active):
    """Borrow start, slope, per-environment step and mask; return a new caller-owned column."""
    if Jaref.shape != Jv.shape or Jaref.shape != efc_active.shape or Jaref.shape[1] != 1 or alpha.shape != (1, 1):
        raise ValueError('expected matching row columns and one step per environment')
    if not Jaref.shape[0]:
        return cx.temp(0, 1)
    trial = cx.binary('mul_rows', Jv, alpha)
    cx.issue('add', trial, Jaref, trial)
    result = cx.select(efc_active, trial, 0.)
    cx.release(trial)
    return result


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(make_constraint_layout(m).nefc_max, G))


def _build(rows, group):
    cx = _conv.Context(group)
    if not rows:
        marker = cx.temp(1, 1)
        shape = cx.shapes[marker.slot]
        cx.instructions.update(Vector=1, DMA=1)

        @nki.jit
        def empty():
            tile = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
            result = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
            nisa.memset(dst=tile, value=0., engine=nisa.vector_engine)
            nisa.dma_copy(dst=result, src=tile)
            return result

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                            empty, (), input_names=(), output_names=('_empty',))
    inputs = (cx.temp(rows, 1), cx.temp(rows, 1), cx.temp(1, 1), cx.temp(rows, 1, nl.int32))
    output = emit(cx, *inputs).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(Jaref, Jv, alpha, efc_active):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((Jaref, Jv, alpha, efc_active)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    cx.instructions['DMA'] += len(inputs) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)], (np.float32, np.float32, np.float32, np.int32))
