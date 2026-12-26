# Copyright 2025 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
"""Decode solved contact rows and apply the net contact wrenches to bodies."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core import contact_body_wrench as _contact_body_wrench
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, ConeType

BINDING = Binding('_postconstraint_contact_wrench', ('efc_force', 'contact_friction', 'contact_adhesion',
                  *_contact_body_wrench.BINDING.reads[1:]), ('cfrc_ext',))


def emit(cx, model, efc_force, contact_friction, contact_adhesion, contact_frame, contact_pos,
         contact_geom, contact_cand, efc_active, subtree_com):
    """Borrow resident inputs, including per-slot adhesion; return an owned (body,6) tile."""
    addresses = make_constraint_layout(model).contact_efc_address
    local = None
    if any(address >= 0 for address in addresses):
        local = cx.temp(len(addresses), 6)
        cx.issue('fill', local, local, 0.)
        for slot, (address, dim) in enumerate(zip(addresses, make_contact_layout(model).contact_dim, strict=True)):
            if address < 0:
                continue
            section = local.rows(slot, 1)
            normal = section.cols(0)
            if model.opt.cone == ConeType.PYRAMIDAL and dim > 1:
                friction = contact_friction.rows(slot, 1)
                for axis in range(dim - 1):
                    positive = efc_force.rows(int(address) + 2 * axis, 1)
                    negative = efc_force.rows(int(address) + 2 * axis + 1, 1)
                    cx.issue('add', normal, normal, positive)
                    cx.issue('add', normal, normal, negative)
                    delta = cx.binary('sub', positive, negative)
                    cx.issue('mul', section.cols(axis + 1), delta, friction.cols(axis))
                    cx.release(delta)
            else:
                for axis in range(dim):
                    cx.issue('copy', section.cols(axis), efc_force.rows(int(address) + axis, 1))
            cx.issue('sub', normal, normal, contact_adhesion.rows(slot, 1))
    wrench = _contact_body_wrench.emit(cx, model, local, contact_frame, contact_pos, contact_geom,
                                       contact_cand, efc_active, subtree_com)
    if local is not None:
        cx.release(local)
    return wrench


def build(model, G=1):
    layout = make_constraint_layout(model)
    slots = len(layout.contact_efc_address)
    sizes = [(layout.nefc_max, 1), *((slots, width) for width in (5, 1, 9, 3, 2, 1)),
             (layout.nefc_max, 1), (model.nbody, 3)]
    contact = any(address >= 0 for address in layout.contact_efc_address)
    friction = model.opt.cone == ConeType.PYRAMIDAL and any(
        address >= 0 and dim > 1 for address, dim in zip(layout.contact_efc_address,
                                                          make_contact_layout(model).contact_dim, strict=True))
    integer = {'contact_geom', 'contact_cand', 'efc_active'}
    cx = _conv.Context(G)
    inputs = {name: cx.temp(*size, nl.int32 if name in integer else nl.float32)
              for name, size in zip(BINDING.reads, sizes, strict=True)
              if name == 'subtree_com' or (contact and (name != 'contact_friction' or friction))}
    reads = tuple(inputs)
    dst = emit(cx, model, *(inputs.get(name) for name in BINDING.reads)).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ports = len(inputs)
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(first, second=None, third=None, fourth=None, fifth=None, sixth=None, seventh=None,
               eighth=None, ninth=None):
        sources = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ports):
            nisa.dma_copy(dst=tiles[index], src=sources[index])
        _conv.execute_ops(tiles, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[dst])
        return output

    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:ports], tuple(np.int32 if name in integer else np.float32 for name in reads))
