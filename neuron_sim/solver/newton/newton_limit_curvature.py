# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: single limit row in resident tiles.
"""Single unilateral row of MakeHessian; lower the caller's stream with execute_ops."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_limit_curvature",
    summary="Newton matrix contribution of a single unilateral limit row, excluding M.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_newton_limit_curvature', ('active', 'efc_D', 'efc_J'), ('limit_curvature',))


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dest, left, right in ops:
        if op == 'limit_outer':
            dst = _conv._view(slots, dest)
            column = _conv._view(slots, left).permute((0, 1, 3, 2)).broadcast(3, dst.shape[3])
            row = _conv._view(slots, right).broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=column, data2=row, op=nl.multiply, engine=nisa.vector_engine)
        else:
            lower(slots, ((op, dest, left, right),))


def _outer(cx, left, right):
    result = cx.temp(left.shape[1], right.shape[1])
    cx.ops.append(('limit_outer', result.ref(), left.ref(), right.ref()))
    cx.instructions['Vector'] += 1
    return result


def emit(cx, active, efc_D, efc_J):
    """Borrow trial active (0/1), D and one J row; return owned (nv,nv), excluding M."""
    if active.shape != (1, 1) or efc_D.shape != (1, 1) or efc_J.shape[0] != 1:
        raise ValueError('expected a single limit row and scalar trial state and weight')
    weight = cx.select(active, efc_D, 0.)
    scaled = _outer(cx, weight, efc_J)
    cx.release(weight)
    result = _outer(cx, efc_J, scaled)
    cx.release(scaled)
    return result


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.nv, G))


def _build(dofs, group):
    cx = _conv.Context(group)
    active, diagonal, jacobian = cx.temp(1, 1, nl.int32), cx.temp(1, 1), cx.temp(1, dofs)
    result = emit(cx, active, diagonal, jacobian).slot
    shapes, types, ops, peak = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), cx.peak

    @nki.jit
    def kernel(state, weight, row):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=state)
        nisa.dma_copy(dst=slots[1], src=weight)
        nisa.dma_copy(dst=slots[2], src=row)
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    cx.instructions['DMA'] += 4
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak,
                        kernel, shapes[:3], (np.int32, np.float32, np.float32))
