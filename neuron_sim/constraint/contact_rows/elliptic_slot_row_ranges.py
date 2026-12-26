# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c, mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0).
# Changes: batched fixed slots; elliptic rows in batched keyframes; resident lookup; project and scatter resident
#   physical slots.
"""Write elliptic rows directly into a caller's initialized constraint tile."""

import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.core import efc_jac as _efc_jac
from neuron_sim.constraint.contact_rows import elliptic_contact_j_rows as _elliptic_contact_j_rows
from neuron_sim.primitives.support.static import body_dof_mask

OPERATOR = Operator(
    name="elliptic_slot_row_ranges",
    summary="Write elliptic rows directly into a caller's initialized constraint tile.",
    reference=(),
    kernel=("emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)


def emit(cx, model, cdof, subtree_com, contact_pos, contact_frame, contact_geom, contact_cand,
         contact_dim, efc_address, efc_J):
    """Mutate [R,nv]; candidate < 0 or address < 0 means no rows for that slot.

    Addresses are active row starts, not the reserved starts of inactive slots.
    All runtime inputs share the [128,G] prefix; frame packs three xyz rows per slot.
    """
    slots, nv, rows = contact_pos.shape[0], model.nv, efc_J.shape[0]
    if (contact_pos.shape != (slots, 3) or contact_frame.shape != (3 * slots, 3)
            or contact_geom.shape != (slots, 2) or efc_J.shape != (rows, nv)
            or cdof.shape != (nv, 6) or subtree_com.shape != (model.nbody, 3)
            or any(field.shape != (slots, 1) for field in (contact_cand, contact_dim, efc_address))):
        raise ValueError('inconsistent fixed slot, row or motion tiles')
    if not (slots and rows and nv):
        return efc_J

    blocks = _efc_jac._tables(cx, body_dof_mask(model)[model.geom_bodyid].astype(np.float32))
    roots = _conv.gather_static(cx, subtree_com, model.body_rootid[model.dof_bodyid])
    ordinal = cx.temp(rows, 1, nl.int32)
    cx.ops.append(('row_iota', ordinal.ref(), None, None))
    cx.instructions['GpSimd'] += 1
    for slot in range(slots):
        geoms = contact_geom.rows(slot, 1)
        left, right = cx.temp(nv, 1), cx.temp(nv, 1)
        _efc_jac._lookup(cx, geoms.cols(0), blocks, left)
        _efc_jac._lookup(cx, geoms.cols(1), blocks, right)
        cx.issue('sub', right, right, left)
        cx.release(left)
        jacp, jacr = _efc_jac._pair_geometry(cx, 1, nv, cdof, roots, contact_pos.rows(slot, 1), right)
        cx.release(right)
        projected = _elliptic_contact_j_rows.emit(cx, contact_frame.rows(3 * slot, 3), jacp, jacr, 6)
        cx.release(jacp)
        cx.release(jacr)

        start = efc_address.rows(slot, 1)
        live = cx.binary('ge', start, 0)
        present = cx.binary('ge', contact_cand.rows(slot, 1), 0)
        cx.issue('mul', live, live, present)
        cx.release(present)
        for direction in range(6):
            allowed = cx.binary('ge', contact_dim.rows(slot, 1), direction + 1)
            cx.issue('mul', allowed, allowed, live)
            address, target = cx.temp(1, 1, nl.int32), cx.temp(1, 1, nl.int32)
            cx.issue('offset', address, start, direction)
            cx.issue('fill', target, target, -1)
            cx.issue('copy_if', target, address, allowed)
            match = cx.temp(rows, 1, nl.uint32)
            cx.ops.append(('row_match', match.ref(), ordinal.ref(), target.ref()))
            cx.ops.append(('row_write', efc_J.ref(), projected.rows(direction * nv, nv).ref(), match.ref()))
            cx.instructions['Vector'] += 2
            for tile in (allowed, address, target, match):
                cx.release(tile)
        cx.release(projected)
        cx.release(live)
    for tile in (ordinal, roots, *(block[-1] for block in blocks)):
        cx.release(tile)
    return efc_J


def execute_ops(tiles, ops):
    for op, dest, left, right in ops:
        if op == 'row_iota':
            dst = _conv._view(tiles, dest)
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1]], [1, dst.shape[2]], [0, 1]], channel_multiplier=0)
        elif op == 'row_match':
            dst = _conv._view(tiles, dest)
            nisa.tensor_tensor(dst=dst, data1=_conv._view(tiles, left),
                               data2=_conv._view(tiles, right).broadcast(2, dst.shape[2]),
                               op=nl.equal, engine=nisa.vector_engine)
        elif op == 'row_write':
            dst = _conv._view(tiles, dest)
            source = tiles[left[0]]
            groups, pitch = source.shape[1:3]
            row = source.ap(pattern=[[groups * pitch, 128], [pitch, groups], [0, dst.shape[2]], [1, dst.shape[3]]],
                            offset=left[1])
            predicate = _conv._view(tiles, right).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=row, predicate=predicate)
        else:
            _efc_jac.execute_ops(tiles, ((op, dest, left, right),))
