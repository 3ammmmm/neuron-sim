# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: isolated pyramid row curvature.
"""Constraint-only Newton curvature for one assembled pyramidal contact."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton.newton_equality_curvature.kernel import execute_ops
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_pyramid_curvature",
    summary="Constraint-only Newton curvature of one assembled pyramidal contact.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_newton_pyramid_curvature', ('efc_J', 'efc_D', 'quadratic'), ('curvature',))


def emit(cx, efc_J, efc_D, quadratic):
    """Borrow one contact's rows and trial quadratic bits; return an owned dense tile."""
    rows, dofs = efc_J.shape
    if rows not in (4, 6, 10) or efc_D.shape != (rows, 1) or quadratic.shape != (rows, 1):
        raise ValueError('expected matching pyramidal edge rows, weights and quadratic bits')
    weights = cx.select(quadratic, efc_D, 0.)
    scaled = cx.temp(1, dofs)
    result = cx.temp(dofs, dofs)
    term = cx.temp(dofs, dofs)
    for index in range(rows):
        row = efc_J.rows(index, 1)
        dest = term if index else result
        cx.ops.append(('curvature_scale', scaled.ref(), row.ref(), weights.rows(index, 1).ref()))
        cx.ops.append(('curvature_outer', dest.ref(), scaled.ref(), row.ref()))
        cx.instructions['Vector'] += 2
        if index:
            cx.issue('add', result, result, term)
    for tile in (term, scaled, weights):
        cx.release(tile)
    return result


def build(m, G=1, *, dim=3):
    return m.cache((__name__, G, dim), lambda: _build(m.nv, G, 2 * (dim - 1)))


def _build(dofs, group, rows):
    cx = _conv.Context(group)
    inputs = cx.temp(rows, dofs), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32)
    result = emit(cx, *inputs).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(efc_J, efc_D, quadratic):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((efc_J, efc_D, quadratic)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    cx.instructions['DMA'] = 4
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, shapes[:3], types[:3])
