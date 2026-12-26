"""Fuse a trial context refresh and the curvature of one static limit row."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton import newton_limit_curvature as _newton_limit_curvature
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_limit_trial",
    summary="Fuses a trial context refresh with the curvature of one static limit row.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_newton_limit_trial', ('efc_J', 'efc_D', 'efc_active', 'efc_frictionloss', 'qacc',
                  'qacc_smooth', 'qfrc_smooth', 'efc_aref', 'M', 'contact_friction'), ('active', 'limit_curvature'))


def emit(cx, model, fields, row):
    """Borrow assembled fields and trial qacc; return owned active mask and row matrix (excluding M)."""
    layout = make_constraint_layout(model)
    if not layout.ne + layout.nf <= row < layout.ne + layout.nf + layout.nl:
        raise ValueError('row must be a joint or tendon limit slot')
    trial = _solver.emit_init_context(cx, model, fields)
    active = trial.pop('active')
    for scratch in trial.values():
        cx.release(scratch)
    matrix = _newton_limit_curvature.emit(cx, active.rows(row, 1), fields['efc_D'].rows(row, 1),
                                          fields['efc_J'].rows(row, 1))
    return active, matrix


def execute_ops(slots, ops):
    _newton_limit_curvature.execute_ops(slots, ops, lower=_solver.execute_ops)


def build(model, G=1, *, row=None):
    layout = make_constraint_layout(model)
    if row is None:
        row = layout.ne + layout.nf
    return model.cache((__name__, G, row), lambda: _build(model, G, row, layout.nefc_max))


def _build(model, group, row, rows):
    cx = _conv.Context(group)
    dofs = model.nv
    sizes = ((rows, dofs), (rows, 1), (rows, 1), (rows, 1), (dofs, 1), (dofs, 1), (dofs, 1), (rows, 1),
             (len(model.M_colind), 1), (len(make_contact_layout(model).contact_dim), 5))
    fields = {key: cx.temp(*size, nl.int32 if key == 'efc_active' else nl.float32)
              for key, size in zip(BINDING.reads, sizes, strict=True)}
    targets = tuple(tile.slot for tile in emit(cx, model, fields, row))
    sources = tuple(key for key, tile in fields.items() if all(tile.shape))
    indices = tuple(fields[key].slot for key in sources)
    shapes, types, ops, peak = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), cx.peak

    @nki.jit
    def kernel(jac, diagonal, enabled, loss, qacc, qacc_smooth, qfrc_smooth, aref, mass, friction=None):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        args = (jac, diagonal, enabled, loss, qacc, qacc_smooth, qfrc_smooth, aref, mass, friction)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for index, shape in enumerate(shapes)]
        for pos, index in enumerate(indices):
            nisa.dma_copy(dst=slots[index], src=args[pos])
        execute_ops(slots, ops)
        outputs = []
        for index in targets:
            output = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    cx.instructions['DMA'] += len(indices) + len(targets)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak, kernel,
                        tuple(shapes[index] for index in indices),
                        tuple(np.int32 if key == 'efc_active' else np.float32 for key in sources),
                        sources, BINDING.writes)
