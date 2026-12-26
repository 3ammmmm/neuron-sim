"""Solver exit writeback, following the masked transpose product."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="solver_final_constraint_force",
    summary="Generalized constraint force at solver exit from the masked final row forces.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_solver_final_constraint_force', ('efc_force', 'efc_active', 'efc_J'), ('qfrc_constraint',))


def emit(cx, efc_force, efc_active, efc_J):
    """Borrow resident inputs; return a fresh [P,G,V,1] tile, owned by the caller."""
    rows, dofs = efc_J.shape
    if efc_force.shape != (rows, 1) or efc_active.shape != efc_force.shape:
        raise ValueError('expected matching force, mask and Jacobian rows')
    if not rows or not dofs:
        return _matvec.emit_jtf(cx, efc_J, efc_force)
    masked = cx.select(efc_active, efc_force, 0.)
    result = _matvec.emit_jtf(cx, efc_J, masked)
    cx.release(masked)
    return result


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    rows = make_constraint_layout(model).nefc_max if model.nv else 0
    cx = _conv.Context(group)
    force = cx.temp(rows, 1)
    mask = cx.temp(rows, 1, nl.int32)
    jac = cx.temp(rows, model.nv)
    dest = emit(cx, force, mask, jac).slot
    if not model.nv:
        sentinel = cx.temp(1, 1)
        cx.issue('fill', sentinel, sentinel, 0.)
        dest = sentinel.slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = BINDING.reads if rows and model.nv else ()
    outputs = BINDING.writes if model.nv else ('_empty',)
    peak = cx.peak
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(efc_force=None, efc_active=None, efc_J=None):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for index, shape in enumerate(shapes)]
        args = (efc_force, efc_active, efc_J)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _matvec.execute_ops(slots, ops)
        out = nl.ndarray(shapes[dest], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[dest])
        return out

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak, kernel,
                        shapes[:len(inputs)], (np.float32, np.int32, np.float32)[:len(inputs)], inputs, outputs)
