# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: resident matvecs.
"""Feed the committed Newton point directly to the next gradient."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.newton import newton_trial_gradient as _newton_trial_gradient
from neuron_sim.solver.newton.newton_commit_point import kernel as _newton_commit_point
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_committed_gradient",
    summary="Gradient of the Newton cost at the committed point of the record stream.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_newton_committed_gradient',
                  ('source_index', 'qacc_records', 'M', 'qfrc_smooth', 'efc_force_records', 'efc_J'),
                  _newton_trial_gradient.BINDING.writes)


def emit(cx, model, source_index, records, mass, smooth, jac):
    """Borrow the record stream and model fields; return three owned columns."""
    qacc, force = _newton_commit_point.emit(cx, source_index, records)
    outputs = _newton_trial_gradient.emit(cx, model, mass, qacc, smooth, jac, force)
    cx.release(qacc)
    cx.release(force)
    return outputs


def build(m, G=1, *, record_count=None):
    count = max(2, m.opt.ls_iterations) if record_count is None else record_count
    rows, dofs = make_constraint_layout(m).nefc_max, m.nv
    cx = _conv.Context(G)
    source = cx.temp(1, 1, nl.int32)
    acc_bank, mass, smooth = cx.temp(count * dofs, 1), cx.temp(len(m.M_colind), 1), cx.temp(dofs, 1)
    force_bank, jac = cx.temp(count * rows, 1), cx.temp(rows, dofs)
    records = [(acc_bank.rows(index * dofs, dofs), force_bank.rows(index * rows, rows)) for index in range(count)]
    outputs = tuple(tile.slot for tile in emit(cx, m, source, records, mass, smooth, jac))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    names = BINDING.reads if rows else BINDING.reads[:4]
    cx.instructions['DMA'] += len(names) + len(outputs)

    @nki.jit
    def kernel(source_index, qacc_records, mass, smooth, force_records=None, jac=None):
        args = (source_index, qacc_records, mass, smooth, force_records, jac)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for index in range(len(names)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _newton_commit_point.execute_ops(slots, ops, _matvec.execute_ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(names)], ('int32',) + ('float32',) * (len(names) - 1), names)
