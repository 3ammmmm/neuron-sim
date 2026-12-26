# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0).
# Changes: elliptic rows in batched keyframes; resident lookup.
"""Project the two sliding directions at a physical contact slot. Lower with execute_ops."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.core import efc_jac as _efc_jac
from neuron_sim.constraint.core.efc_jac import execute_ops as execute_ops
from neuron_sim.primitives.support.static import body_dof_mask

OPERATOR = Operator(
    name="elliptic_slot_columns",
    summary="Project the two sliding directions of the contact frame at one physical contact slot.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, model, slot, cdof, subtree_com, contact_pos, contact_frame, contact_geom, contact_cand,
         contact_dist, contact_includemargin, *, dest=None):
    """Project one physical slot shared by the batch, not a compact contact index.

    After [128,G], pos/frame/geom are [K,3], [3*K,3], [K,2]; cand,
    dist and includemargin are [K,1]. Geometry IDs are in contact-frame
    order. The caller owns the [2*nv,1] result or supplies a disjoint view.
    """
    nv = model.nv
    count = contact_pos.shape[0]
    if (contact_pos.shape != (count, 3) or contact_frame.shape != (3 * count, 3) or
            contact_geom.shape != (count, 2) or any(field.shape != (count, 1) for field in
            (contact_cand, contact_dist, contact_includemargin)) or not 0 <= slot < count):
        raise ValueError('expected a physical slot and matching contact tables')
    if dest is None:
        dest = cx.temp(2 * nv, 1)
    elif dest.shape != (2 * nv, 1):
        raise ValueError('expected two tangent rows')
    if not nv:
        return dest

    blocks = _efc_jac._tables(cx, body_dof_mask(model)[model.geom_bodyid].astype(np.float32))
    left, right = cx.temp(nv, 1), cx.temp(nv, 1)
    geoms = contact_geom.rows(slot, 1)
    for side, mask in enumerate((left, right)):
        _efc_jac._lookup(cx, geoms.cols(side), blocks, mask)
    cx.issue('sub', right, right, left)
    cx.release(left)
    for _, _, _, table in blocks:
        cx.release(table)
    roots = _conv.gather_static(cx, subtree_com, model.body_rootid[model.dof_bodyid])
    jacp, jacr = _efc_jac._pair_geometry(cx, 1, nv, cdof, roots, contact_pos.rows(slot, 1), right)
    for tile in (right, roots, jacr):
        cx.release(tile)

    active = cx.binary('greater', contact_includemargin.rows(slot, 1), contact_dist.rows(slot, 1))
    present = cx.binary('ge', contact_cand.rows(slot, 1), 0)
    cx.issue('mul', active, active, present)
    cx.release(present)
    predicate = cx.temp(nv, 1)
    cx.issue('fill', predicate, predicate, 1.)
    cx.issue('mul_rows', predicate, predicate, active)
    cx.release(active)
    products, row = cx.temp(nv, 3), cx.temp(nv, 1)
    cx.issue('fill', dest, dest, 0.)
    for direction in range(2):
        cx.issue('mul_rows', products, jacp, contact_frame.rows(3 * slot + 1 + direction, 1))
        cx.issue('sum_cols', row, products)
        cx.issue('copy_if', dest.rows(direction * nv, nv), row, predicate)
    for tile in (products, row, predicate, jacp):
        cx.release(tile)
    return dest
