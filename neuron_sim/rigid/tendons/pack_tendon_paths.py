# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched path offsets. initialize and pack in SBUF.
"""Produce all four public tendon path fields from this frame's local records."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.tendons import tendon_path_batch_write as _tendon_path_batch_write, tendon_path_store as _tendon_path_store
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="pack_tendon_paths",
    summary="All four public tendon path fields from one frame's local records.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_pack_tendon_paths', ('ten_wrapnum', 'path_obj', 'path_xpos'),
                  ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos'))


def emit(cx, ten_wrapnum, path_obj, path_xpos, nwrap):
    wrap_obj = cx.temp(2 * nwrap, 1, nl.int32)
    wrap_xpos = cx.temp(2 * nwrap, 3)
    if nwrap:
        for table in (wrap_obj, wrap_xpos):
            cx.issue('fill', table, table, 0)
    return _tendon_path_batch_write.emit(cx, ten_wrapnum, path_obj, path_xpos, wrap_obj, wrap_xpos)


def build(model, G=1, *, capacity=None):
    """Specialize the table dimensions, not counts, addresses or path values."""
    return model.cache((__name__, G, capacity), lambda: _build(model, G, capacity))


def _build(model, G, capacity):
    cx = _conv.Context(G)
    tendons, nwrap = len(model.tendon_type), len(model.wrap_type)
    rows = tendons * (2 * nwrap if capacity is None else capacity)
    fields = cx.temp(tendons, 1, nl.int32), cx.temp(rows, 1, nl.int32), cx.temp(rows, 3)
    targets = tuple(tile.slot for tile in emit(cx, *fields, nwrap))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(fields) + len(targets)

    @nki.jit
    def kernel(ten_wrapnum, path_obj, path_xpos):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((ten_wrapnum, path_obj, path_xpos)):
            nisa.dma_copy(dst=slots[index], src=field)
        _tendon_path_store.execute_ops(slots, ops)
        outputs = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(fields)], (np.int32, np.int32, np.float32))
