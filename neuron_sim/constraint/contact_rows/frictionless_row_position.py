# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: copy only the two row fields; predicate both resident fields.
"""Position fields of one supplied frictionless contact row per environment."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="frictionless_row_position",
    summary="Position and margin fields of one supplied frictionless contact row per environment.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_frictionless_row_position', ('contact_dist', 'contact_includemargin', 'valid'),
                  ('efc_pos', 'efc_margin'))


def emit(cx, contact_dist, contact_includemargin, valid):
    """Borrow three scalar tiles; return new (efc_pos, efc_margin) tiles, zero for invalid rows."""
    if any(tile.shape != (1, 1) for tile in (contact_dist, contact_includemargin, valid)):
        raise ValueError('expected one contact row per environment')
    return cx.select(valid, contact_dist, 0.), cx.select(valid, contact_includemargin, 0.)


def build(m, G=1):
    """Standalone probe of the resident emitter; no model layout or row address is needed."""
    cx = _conv.Context(G)
    inputs = [cx.temp(1, 1, dtype) for dtype in (nl.float32, nl.float32, nl.int32)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(contact_dist, contact_includemargin, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((contact_dist, contact_includemargin, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            field = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            results.append(field)
        return tuple(results)

    cx.instructions['DMA'] += len(inputs) + len(outputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:3], (np.float32, np.float32, np.int32))
