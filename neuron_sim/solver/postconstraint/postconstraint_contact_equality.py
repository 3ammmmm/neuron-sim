# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
"""Compose contact and equality wrenches about each body's root COM."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core import contact_body_wrench as _contact_body_wrench
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint import postconstraint_equality_force as _postconstraint_equality_force
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="postconstraint_contact_equality",
    summary="Compose contact and equality wrenches about the root centre of mass of each body.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_postconstraint_contact_equality', _contact_body_wrench.BINDING.reads +
                  ('efc_force', 'xpos', 'xquat'), ('cfrc_ext',))


def emit(cx, model, local_force, contact_frame, contact_pos, contact_geom, contact_cand, efc_active,
         subtree_com, efc_force, xpos, xquat):
    """Borrow resident inputs; return one owned (nbody,6) world torque:force tile."""
    contact = _contact_body_wrench.emit(cx, model, local_force, contact_frame, contact_pos, contact_geom,
                                        contact_cand, efc_active, subtree_com)
    equality = _postconstraint_equality_force.emit(cx, model, efc_force, xpos, xquat, subtree_com)
    cx.issue('add', contact, contact, equality)
    cx.release(equality)
    return contact


def build(model, G=1):
    """Standalone measurement wrapper; keep both partial results in SBUF."""
    layout = make_constraint_layout(model)
    slots = len(layout.contact_efc_address)
    bodies = model.nbody
    sizes = [(slots, width) for width in (6, 9, 3, 2, 1)] + [
        (layout.nefc_max, 1), (bodies, 3), (layout.nefc_max, 1), (bodies, 3), (bodies, 4)]
    contact = any(address >= 0 for address in layout.contact_efc_address)
    equality = any(family.name in ('equality_connect', 'equality_weld') and family.rows.stop > family.rows.start
                   for family in layout.families)
    integer = {'contact_geom', 'contact_cand', 'efc_active'}
    cx = _conv.Context(G)
    inputs = {name: cx.temp(*size, nl.int32 if name in integer else nl.float32)
              for name, size, needed in zip(BINDING.reads, sizes, [contact] * 6 + [True] + [equality] * 3,
                                            strict=True) if needed}
    dst = emit(cx, model, *(inputs.get(name) for name in BINDING.reads)).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ports = len(inputs)
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(first, second=None, third=None, fourth=None, fifth=None, sixth=None, seventh=None,
               eighth=None, ninth=None, tenth=None):
        sources = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ports):
            nisa.dma_copy(dst=tiles[index], src=sources[index])
        _conv.execute_ops(tiles, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[dst])
        return output

    return _conv.Kernel(BINDING.segment, tuple(inputs), BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:ports], tuple(np.int32 if name in integer else np.float32 for name in inputs))
