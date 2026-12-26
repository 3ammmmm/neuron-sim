# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: isolate PrimalEval derivative sums; resident masked row reductions.
"""Per-environment slope and curvature of a single line-search candidate."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch import linesearch_delta_sum as _linesearch_delta_sum
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.types import Binding

BINDING = Binding('_linesearch_derivative_sum', ('mass_slope', 'mass_curvature', 'row_slope',
                                                'row_curvature', 'efc_active'), ('slope', 'curvature'))


def emit(cx, mass_slope, mass_curvature, row_slope, row_curvature, efc_active):
    """Borrow component tiles; return two caller-owned scalars for lowering by _solver.execute_ops."""
    slope = _linesearch_delta_sum.emit(cx, mass_slope, row_slope, efc_active)
    curvature = _linesearch_delta_sum.emit(cx, mass_curvature, row_curvature, efc_active)
    return slope, curvature


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(make_constraint_layout(m).nefc_max, G))


def _build(rows, group):
    cx = _conv.Context(group)
    sources = (cx.temp(1, 1), cx.temp(1, 1), cx.temp(rows, 1), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *sources))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    names = BINDING.reads if rows else BINDING.reads[:2]
    cx.instructions['DMA'] += len(names) + len(outputs)

    def lower(arguments):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for index, source in enumerate(arguments):
            nisa.dma_copy(dst=slots[index], src=source)
        _solver.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    if rows:
        @nki.jit
        def kernel(mass_slope, mass_curvature, row_slope, row_curvature, efc_active):
            return lower((mass_slope, mass_curvature, row_slope, row_curvature, efc_active))
    else:
        @nki.jit
        def kernel(mass_slope, mass_curvature):
            return lower((mass_slope, mass_curvature))

    input_types = (np.float32, np.float32, np.float32, np.float32, np.int32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(names)], input_types[:len(names)],
                        input_names=names)
