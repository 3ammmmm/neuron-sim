# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: compose resident mass and cone emitters.
"""One Newton trial: raw mass plus one cone and the active equality rows."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton.newton_equality_curvature import kernel as _newton_equality_curvature
from neuron_sim.solver.newton import newton_mass_cone as _newton_mass_cone
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.types import Binding

BINDING = Binding('_newton_eq_cone_block', ('M', 'efc_J', 'efc_D', 'active', 'efc_active', 'Jaref', 'fri'),
                  ('curvature',))


def _cone_slice(model, cone):
    cones = cone_rows(model)
    return int(cones.rows[cone, 0]), int(cones.valid[cone].sum())


def emit(cx, model, matrix, efc_J, efc_D, active, efc_active, Jaref, fri, cone=0):
    """Borrow full row tiles and the selected cone's friction vector; return owned dense curvature."""
    start, dim = _cone_slice(model, cone)
    block = _newton_mass_cone.emit(cx, model, matrix, efc_active.rows(start, dim), efc_D.rows(start, dim),
                                  Jaref.rows(start, dim), fri, efc_J.rows(start, dim))
    ne = make_constraint_layout(model).ne
    if ne:
        _newton_equality_curvature.emit_equality_curvature(cx, block, efc_J.rows(0, ne), efc_D.rows(0, ne),
                                                          active.rows(0, ne))
    return block


def execute_ops(slots, ops):
    _newton_equality_curvature.execute_ops(slots, ops, lower=_newton_mass_cone.execute_ops)


def build(m, G=1, *, cone=0):
    return m.cache((__name__, G, cone), lambda: _build(m, G, cone))


def _build(model, group, cone):
    cx = _conv.Context(group)
    rows = make_constraint_layout(model).nefc_max
    _, dim = _cone_slice(model, cone)
    fields = (cx.temp(model.nC, 1), cx.temp(rows, model.nv), cx.temp(rows, 1), cx.temp(rows, 1, nl.int32),
              cx.temp(rows, 1, nl.int32), cx.temp(rows, 1), cx.temp(dim, 1))
    result = emit(cx, model, *fields, cone=cone).slot
    shapes, dtypes, ops, peak = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), cx.peak

    @nki.jit
    def kernel(matrix, efc_J, efc_D, active, efc_active, Jaref, fri):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((matrix, efc_J, efc_D, active, efc_active, Jaref, fri)):
            nisa.dma_copy(dst=slots[index], src=source.reshape(shapes[index]))
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    count = len(fields)
    cx.instructions['DMA'] += count + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak, kernel,
                        (shapes[0][:3], *shapes[1:count]), dtypes[:count])
