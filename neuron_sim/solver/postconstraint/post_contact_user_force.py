# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
"""Contact and user contributions to mj_rnePostConstraint, in one Context."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core import contact_body_wrench as _contact_body_wrench
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint import post_user_wrench as _post_user_wrench
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="post_contact_user_force",
    summary="External body wrenches from contact forces and user-applied loads, composed in one context.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_post_contact_user_force', ('subtree_com', 'xfrc_applied', 'xipos',
                  *_contact_body_wrench.BINDING.reads[:-1]), ('cfrc_ext',))


def emit(cx, model, local_force, contact_frame, contact_pos, contact_geom, contact_cand, efc_active,
         subtree_com, xfrc_applied, xipos):
    """Borrow both sets of source tiles; return owned body rows of world torque:force."""
    contact = _contact_body_wrench.emit(cx, model, local_force, contact_frame, contact_pos, contact_geom,
                                        contact_cand, efc_active, subtree_com)
    user = _post_user_wrench.emit(cx, model, xfrc_applied, xipos, subtree_com)
    cx.issue('add', contact, contact, user)
    cx.release(user)
    return contact


def build(model, G=1):
    """Standalone tensor ports; omit empty contact ports on models without contact rows."""
    cx = _conv.Context(G)
    layout = make_constraint_layout(model)
    count = len(layout.contact_efc_address)
    sizes = [(model.nbody, width) for width in (3, 6, 3)]
    if any(address >= 0 for address in layout.contact_efc_address):
        sizes.extend((count, width) for width in (6, 9, 3, 2, 1))
        sizes.append((layout.nefc_max, 1))
    ports = len(sizes)
    reads = BINDING.reads[:ports]
    integer = {'contact_geom', 'contact_cand', 'efc_active'}
    fields = [cx.temp(*size, nl.int32 if name in integer else nl.float32)
              for name, size in zip(reads, sizes, strict=True)]
    contacts = fields[3:] or [None] * 6
    dst = emit(cx, model, *contacts, *fields[:3]).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(subtree_com, xfrc_applied, xipos, local_force=None, contact_frame=None, contact_pos=None,
               contact_geom=None, contact_cand=None, efc_active=None):
        sources = (subtree_com, xfrc_applied, xipos, local_force, contact_frame, contact_pos, contact_geom,
                   contact_cand, efc_active)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ports):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dst])
        return output

    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, shapes[:ports],
                        tuple(np.int32 if name in integer else np.float32 for name in reads))
