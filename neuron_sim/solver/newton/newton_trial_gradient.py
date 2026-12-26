# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: resident matvecs.
"""Evaluate the Newton gradient without taking a solver step."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_trial_gradient",
    summary="Gradient of the Newton cost at a trial point, without a solver step.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_newton_trial_gradient', ('M', 'qacc', 'qfrc_smooth', 'efc_J', 'efc_force'),
                  ('Ma', 'qfrc_constraint', 'grad'))


def emit(cx, model, mass, qacc, qfrc_smooth, efc_J, efc_force):
    """Borrow resident inputs; return three owned tiles. Lower with _matvec.execute_ops."""
    ma = _matvec.emit_mp(cx, model, mass, qacc)
    constraint = _matvec.emit_jtf(cx, efc_J, efc_force)
    grad = cx.binary('sub', ma, qfrc_smooth)
    cx.issue('sub', grad, grad, constraint)
    return ma, constraint, grad


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    rows = make_constraint_layout(model).nefc_max
    dofs = model.nv
    cx = _conv.Context(group)
    inputs = (cx.temp(len(model.M_colind), 1), cx.temp(dofs, 1), cx.temp(dofs, 1),
              cx.temp(rows, dofs), cx.temp(rows, 1))
    outputs = tuple(tile.slot for tile in emit(cx, model, *inputs))
    shapes, ops, peak = tuple(cx.shapes), tuple(cx.ops), cx.peak

    def lower(args):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) if shape[2] else None for shape in shapes]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _matvec.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    if rows:
        @nki.jit
        def kernel(mass, trial, smooth, jac, force):
            return lower((mass, trial, smooth, jac, force))
    else:
        @nki.jit
        def kernel(mass, trial, smooth):
            return lower((mass, trial, smooth))

    names = BINDING.reads if rows else BINDING.reads[:3]
    cx.instructions['DMA'] += len(names) + len(outputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak,
                        kernel, shapes[:len(names)], input_names=names)
