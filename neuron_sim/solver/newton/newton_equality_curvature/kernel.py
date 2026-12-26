"""Inline weighted equality-row outer products for a resident dense matrix."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('_newton_equality_curvature', ('mass', 'efc_J', 'efc_D', 'efc_active'), ('mass',))


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dest, left, right in ops:
        if op in ('curvature_scale', 'curvature_outer'):
            dst = _conv._view(slots, dest)
            lhs = _conv._view(slots, left)
            rhs = _conv._view(slots, right)
            if op == 'curvature_scale':
                rhs = rhs.broadcast(3, dst.shape[3])
            else:
                lhs = lhs.permute((0, 1, 3, 2)).broadcast(3, dst.shape[3])
                rhs = rhs.broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=lhs, data2=rhs, op=nl.multiply, engine=nisa.vector_engine)
        else:
            lower(slots, ((op, dest, left, right),))


def emit_equality_curvature(cx, mass, efc_J, efc_D, efc_active):
    """Accumulate into borrowed mass; J, D and the int32 mask contain only equality rows."""
    rows, dofs = efc_J.shape
    if mass.shape != (dofs, dofs) or efc_D.shape != (rows, 1) or efc_active.shape != (rows, 1):
        raise ValueError('incompatible equality curvature tiles')
    if not rows or not dofs:
        return mass
    weights = cx.select(efc_active, efc_D, 0.)
    weighted = cx.temp(1, dofs)
    total = cx.temp(dofs, dofs)
    term = cx.temp(dofs, dofs) if rows > 1 else total
    for index in range(rows):
        row = efc_J.rows(index, 1)
        dst = term if index else total
        cx.ops.append(('curvature_scale', weighted.ref(), row.ref(), weights.rows(index, 1).ref()))
        cx.ops.append(('curvature_outer', dst.ref(), weighted.ref(), row.ref()))
        cx.instructions['Vector'] += 2
        if index:
            cx.issue('add', total, total, term)
    cx.issue('add', mass, mass, total)
    if rows > 1:
        cx.release(term)
    for tile in (total, weighted, weights):
        cx.release(tile)
    return mass


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.nv, make_constraint_layout(m).ne, G))


def _build(dofs, rows, group):
    cx = _conv.Context(group)
    mass = cx.temp(dofs, dofs)
    if rows:
        jac = cx.temp(rows, dofs)
        diagonal = cx.temp(rows, 1)
        active = cx.temp(rows, 1, nl.int32)
        emit_equality_curvature(cx, mass, jac, diagonal, active)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    def lower(args):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[0], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[0])
        return output

    if rows:
        @nki.jit
        def kernel(matrix, jacobian, weights, mask):
            return lower((matrix, jacobian, weights, mask))
    else:
        @nki.jit
        def kernel(matrix):
            return lower((matrix,))

    names = BINDING.reads if rows else BINDING.reads[:1]
    cx.instructions['DMA'] = len(names) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(names)],
                        (np.float32, np.float32, np.float32, np.int32)[:len(names)], input_names=names)
