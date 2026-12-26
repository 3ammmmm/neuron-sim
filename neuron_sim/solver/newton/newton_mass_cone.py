# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: compose resident mass and cone emitters.
"""Assemble the Newton mass term and one selected elliptic contact."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton import newton_cone_curvature as _newton_cone_curvature
from neuron_sim.solver.newton.newton_cone_curvature import execute_ops
from neuron_sim.solver.newton.newton_mass_base.kernel import emit_mass_base
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_mass_cone",
    summary="Newton matrix of the mass term plus one selected elliptic contact.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_newton_mass_cone', ('M', 'efc_active', 'efc_D', 'Jaref', 'fri', 'efc_J'), ('mass_cone',))


def emit(cx, model, matrix, active, diagonal, residual, friction, jacobian):
    """Borrow the raw CSR and one cone's rows; return an owned [nv,nv] tile."""
    contact = _newton_cone_curvature.emit(cx, active, diagonal, residual, friction, jacobian)
    mass = emit_mass_base(cx, model, matrix)
    cx.issue('add', mass, mass, contact)
    cx.release(contact)
    return mass


def _build(model, group, dim):
    cx = _conv.Context(group)
    fields = (cx.temp(model.nC, 1), cx.temp(dim, 1, nl.int32), *(cx.temp(dim, 1) for _ in range(3)),
              cx.temp(dim, model.nv))
    result = emit(cx, model, *fields).slot
    shapes, dtypes, ops, peak = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), cx.peak

    @nki.jit
    def kernel(matrix, active, diagonal, residual, friction, jacobian):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((matrix, active, diagonal, residual, friction, jacobian)):
            nisa.dma_copy(dst=slots[index], src=source.reshape(shapes[index]))
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    count = len(fields)
    cx.instructions['DMA'] += count + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak, kernel,
                        (shapes[0][:3], *shapes[1:count]), dtypes[:count])


def build(m, G=1, *, dim=3):
    return m.cache((__name__, G, dim), lambda: _build(m, G, dim))
