# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: batched NumPy, static condim groups.
"""Net contact wrenches from runtime C-order rows and slot-aligned adhesive pulls."""
# Adapted from _fixed_slot_body_contact_force and mj_contactForce (MuJoCo 4.1.0).

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core import contact_body_wrench as _contact_body_wrench, contact_without_force_rows
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.core.fixed_slot_body_contact_force import execute_ops as execute_ops
from neuron_sim.types import Binding
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_adhesion_body_force",
    summary="Net contact wrenches per body from contact rows and slot-aligned adhesive pulls.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

BINDING = Binding('contact_adhesion_body_force', ('subtree_com', 'contact_cand', 'efc_address', 'contact_dim',
                  'efc_force', 'contact_friction', 'contact_frame', 'contact_pos', 'contact_geom',
                  'contact_adhesion'), ('cfrc_ext',))


def emit(cx, model, subtree_com, candidate, address, dim, force, friction, frame, pos, geom, adhesion):
    """Borrow same-frame tiles; return owned world torque:force rows about root COMs.

    Nonnegative addresses of occupied slots index complete intervals in force.
    Adhesion is a float32 column in slot order, not a body or actuator field.
    """
    layout = make_constraint_layout(model)
    if not any(dest >= 0 for dest in layout.contact_efc_address):
        result = cx.temp(model.nbody, 6)
        cx.issue('fill', result, result, 0.)
        return result
    if adhesion.shape != candidate.shape or cx.dtypes[adhesion.slot] != nl.float32:
        raise ValueError('expected one float32 adhesion per contact slot')
    geometry, index, valid, local = contact_without_force_rows.emit(
        cx, candidate, address, dim, friction, force, model.opt.cone)
    cx.release(geometry)
    cx.release(index)
    normal = local.cols(0)
    cx.issue('sub', normal, normal, adhesion)
    active = cx.temp(layout.nefc_max, 1, nl.int32)
    cx.issue('fill', active, active, 0)
    for slot, dest in enumerate(layout.contact_efc_address):
        if dest >= 0:
            cx.issue('copy', active.rows(int(dest), 1), valid.rows(slot, 1).cols(0))
    cx.release(valid)
    result = _contact_body_wrench.emit(cx, model, local, frame, pos, geom, candidate, active, subtree_com)
    cx.release(active)
    cx.release(local)
    return result


def _build(model, G=1):
    """Standalone private tensor ports; fused callers can use emit and execute_ops."""
    layout = make_constraint_layout(model)
    count = len(layout.contact_efc_address)
    sizes = [(model.nbody, 3), (count, 1), (count, 1), (count, 1), (layout.nefc_max, 1),
             (count, 5), (count, 9), (count, 3), (count, 2), (count, 1)]
    reads = BINDING.reads if any(dest >= 0 for dest in layout.contact_efc_address) else BINDING.reads[:1]
    integer = {'contact_cand', 'efc_address', 'contact_dim', 'contact_geom'}
    cx = _conv.Context(G)
    ports = len(reads)
    inputs = [cx.temp(*size, nl.int32 if name in integer else nl.float32)
              for name, size in zip(reads, sizes[:ports], strict=True)]
    dest = emit(cx, model, *inputs, *([None] * (len(sizes) - ports))).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(com, cand=None, addr=None, dim=None, force=None, friction=None, frame=None, pos=None, geom=None,
               adhesion=None):
        sources = (com, cand, addr, dim, force, friction, frame, pos, geom, adhesion)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ports):
            nisa.dma_copy(dst=tiles[index], src=sources[index])
        execute_ops(tiles, ops)
        output = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[dest])
        return output

    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, shapes[:ports],
                        tuple(np.int32 if name in integer else np.float32 for name in reads))


def build(model, G=1):
    return model.cache((__name__, G), lambda: _build(model, G))
