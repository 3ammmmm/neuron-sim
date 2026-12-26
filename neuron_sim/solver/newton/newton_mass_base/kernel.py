# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: static CSR copies for the Newton mass term.
"""Expand the raw lower-CSR inertia into the Newton iteration's resident mass tile."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.types import Binding

BINDING = Binding('_newton_mass_base', ('M',), ('mass',))


def emit_mass_base(cx, model, matrix):
    """Borrow [nC, 1] raw M and return a fresh [nv, nv] tile owned by the caller."""
    rows, cols, _, lower = mass_indices(model)
    if matrix.shape != (model.nC, 1):
        raise ValueError('expected raw lower-CSR mass tile')
    mass = cx.temp(model.nv, model.nv)
    if len(rows) + len(lower) < model.nv**2:
        cx.issue('fill', mass, mass, 0.)
    for address, (row, col) in enumerate(zip(rows, cols, strict=True)):
        row, col = int(row), int(col)
        value = matrix.rows(address, 1)
        cx.issue('copy', mass.rows(row, 1).cols(col), value)
        if row != col:
            cx.issue('copy', mass.rows(col, 1).cols(row), value)
    return mass


def _build(model, group):
    cx = _conv.Context(group)
    raw = cx.temp(model.nC, 1)
    mass = emit_mass_base(cx, model, raw)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    raw_slot, mass_slot = raw.slot, mass.slot
    cx.instructions['DMA'] += 2

    @nki.jit
    def kernel(matrix):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[raw_slot], src=matrix.reshape(shapes[raw_slot]))
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[mass_slot], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[mass_slot])
        return result

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, (shapes[raw_slot][:3],))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))
