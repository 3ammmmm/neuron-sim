# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: single-row friction cost Hessian.
"""Newton curvature contribution of one friction-loss row per environment."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton.newton_equality_curvature.kernel import execute_ops
from neuron_sim.types import Binding

BINDING = Binding('_newton_friction_curvature', ('efc_J', 'efc_D', 'quadratic'), ('curvature',))


def emit(cx, efc_J, efc_D, quadratic):
    """Borrow a friction row and its solver Context.active bit, not the row-presence bit."""
    rows, dofs = efc_J.shape
    if rows != 1 or efc_D.shape != (1, 1) or quadratic.shape != (1, 1):
        raise ValueError('expected one Jacobian row, scalar weight and scalar segment mask')
    weight = cx.select(quadratic, efc_D, 0.)
    weighted = cx.temp(1, dofs)
    result = cx.temp(dofs, dofs)
    cx.ops.append(('curvature_scale', weighted.ref(), efc_J.ref(), weight.ref()))
    cx.ops.append(('curvature_outer', result.ref(), weighted.ref(), efc_J.ref()))
    cx.instructions['Vector'] += 2
    cx.release(weighted)
    cx.release(weight)
    return result


def build(m, G=1):
    cx = _conv.Context(G)
    args = cx.temp(1, m.nv), cx.temp(1, 1), cx.temp(1, 1, nl.int32)
    result = emit(cx, *args).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(efc_J, efc_D, quadratic):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((efc_J, efc_D, quadratic)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        curvature = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=curvature, src=slots[result])
        return curvature

    cx.instructions['DMA'] = 4
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:3], (np.float32, np.float32, np.int32))
