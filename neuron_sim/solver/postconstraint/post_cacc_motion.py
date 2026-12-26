# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched cacc via shared sweep.
"""The acceleration-only forward pass on resident NKI tiles."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.postconstraint import (
    body_own_acceleration as _body_own_acceleration,
    postacc_world_seed as _postacc_world_seed,
    postconstraint_cacc_scan as _postconstraint_cacc_scan,
)
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint.postconstraint_velocity_term import kernel as _postconstraint_velocity_term
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="post_cacc_motion",
    summary="Body accelerations after the constraint solve, from velocity products, own dof accelerations and a forward scan.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_post_cacc_motion', ('cdof', 'cdof_dot', 'qvel', 'qacc'), ('cacc',))


def emit(cx, model, cdof, cdof_dot, qvel, qacc):
    """Borrow motion tiles; return a caller-owned (nbody, 6) acceleration tile."""
    local = _postconstraint_velocity_term.emit(cx, model, cdof_dot, qvel)
    for body, count in enumerate(model.body_dofnum):
        if count:
            start = int(model.body_dofadr[body])
            own = _body_own_acceleration.emit(cx, range(start, start + int(count)), cdof, qacc)
            row = local.rows(body, 1)
            cx.issue('add', row, row, own)
            cx.release(own)
    world = _postacc_world_seed.emit(cx, model)
    cacc = _postconstraint_cacc_scan.emit(cx, model, world, local)
    cx.release(world)
    cx.release(local)
    return cacc


def build(model, G=1):
    return model.cache((__name__, G), lambda: _build(model, G))


def _build(model, group):
    cx = _conv.Context(group)
    motion = [cx.temp(model.nv, width) for width in (6, 6, 1, 1)]
    dest = emit(cx, model, *motion).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    inputs = BINDING.reads if model.nv else ()
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def kernel(cdof=None, cdof_dot=None, qvel=None, qacc=None):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) if shape[2] else None for shape in shapes]
        if inputs:
            for index, field in enumerate((cdof, cdof_dot, qvel, qacc)):
                nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dest])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)], input_names=inputs)
