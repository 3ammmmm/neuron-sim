# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: batched fixed-slot spans; emit per-row validity masks.
"""Expand same-frame contact metadata in fixed-slot (not compact contact) order."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.core.contact_compact.kernel import execute_ops as execute_ops
from neuron_sim.types import Binding, ConeType

OPERATOR = Operator(
    name="contact_force_row_ranges",
    summary="Per-slot constraint row indices and validity masks of contact forces in fixed-slot order.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('contact_force_row_ranges', ('contact_cand', 'efc_address', 'contact_dim'),
                  ('row_index', 'row_valid'))


def emit(cx, candidate, address, dim, cone):
    """Borrow three int32 slot columns; return owned index/valid tiles (-1/0 for padding)."""
    slots, columns = candidate.shape
    if columns != 1 or any(field.shape != candidate.shape or cx.dtypes[field.slot] != nl.int32
                           for field in (candidate, address, dim)):
        raise ValueError('expected three matching int32 slot columns')
    pyramidal = ConeType(cone) == ConeType.PYRAMIDAL
    width = 10 if pyramidal else 6
    index, valid = (cx.temp(slots, width, nl.int32) for _ in range(2))
    occupied, scratch, row = (cx.temp(slots, 1, nl.int32) for _ in range(3))
    cx.issue('ge', occupied, candidate, 0)
    cx.issue('ge', scratch, address, 0)
    cx.issue('mul', occupied, occupied, scratch)
    cx.issue('fill', index, index, -1)
    for offset in range(width):
        min_dim = offset // 2 + 2 if pyramidal and offset else offset + 1
        live = valid.cols(offset)
        cx.issue('ge', scratch, dim, min_dim)
        cx.issue('mul', live, occupied, scratch)
        if offset:
            cx.issue('fill', scratch, scratch, offset)
            cx.ops.append(('compact_add_int32', row.ref(), address.ref(), scratch.ref()))
            cx.instructions['GpSimd'] += 1
        cx.issue('copy_if', index.cols(offset), row if offset else address, live)
    for tile in (row, scratch, occupied):
        cx.release(tile)
    return index, valid


def _build(slots, cone, group):
    cx = _conv.Context(group)
    inputs = tuple(cx.temp(slots, 1, nl.int32) for _ in BINDING.reads)
    dests = tuple(tile.slot for tile in emit(cx, *inputs, cone))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(contact_cand, efc_address, contact_dim):
        tiles = [nl.ndarray(shape, nl.int32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((contact_cand, efc_address, contact_dim)):
            nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        outputs = tuple(nl.ndarray(shapes[dest], nl.int32, buffer=nl.shared_hbm) for dest in dests)
        for index, dest in enumerate(dests):
            nisa.dma_copy(dst=outputs[index], src=tiles[dest])
        return outputs

    cx.instructions['DMA'] += len(inputs) + len(dests)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, shapes[:3], (np.int32,) * 3)


def build(m, G=1):
    """Build for private physical-batch tiles; no force buffer or precomputed stop input."""
    return m.cache((__name__, G), lambda: _build(make_contact_layout(m).ncon_max, m.opt.cone, G))
