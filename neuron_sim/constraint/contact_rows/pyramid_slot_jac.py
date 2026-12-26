# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops; resident per-lane geometry lookup.
"""Update only the pyramidal part of efc_J from the physical contact records."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.core import efc_jac as _efc_jac
from neuron_sim.constraint.contact_rows.pyramid_row_pair import kernel as _pyramid_row_pair
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.types import Binding, ConstraintType

OPERATOR = Operator(
    name="pyramid_slot_jac",
    summary="Update only the pyramidal part of the constraint Jacobian from the physical contact records.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_pyramid_slot_jac', ('cdof', 'subtree_com', 'contact_geom', 'contact_pos', 'contact_frame',
                                        'contact_friction', 'contact_cand', 'contact_dist', 'contact_includemargin',
                                        'efc_J'), ('efc_J',))


def emit(cx, model, cdof, com, geom, pos, frame, friction, cand, dist, margin, dest):
    """Overwrite physical pyramid rows in the borrowed, flattened [nefc*nv,1] destination."""
    layout = make_constraint_layout(model)
    slots = np.unique(layout.efc_id[layout.efc_type == ConstraintType.CONTACT_PYRAMIDAL])
    nv = model.nv
    if not len(slots) or not nv:
        return
    dims = make_contact_layout(model).contact_dim
    blocks = _efc_jac._tables(cx, body_dof_mask(model)[model.geom_bodyid].astype(np.float32))
    roots = _conv.gather_static(cx, com, model.body_rootid[model.dof_bodyid])
    for slot in slots.tolist():
        dim = int(dims[slot])
        first, second = cx.temp(nv, 1), cx.temp(nv, 1)
        for side, mask in enumerate((first, second)):
            _efc_jac._lookup(cx, geom.rows(slot, 1).cols(side), blocks, mask)
        cx.issue('sub', second, second, first)
        cx.release(first)
        linear, angular = _efc_jac._pair_geometry(cx, 1, nv, cdof, roots, pos.rows(slot, 1), second)
        cx.release(second)
        directions, products = cx.temp(dim * nv, 1), cx.temp(nv, 3)
        for axis in range(dim):
            cx.issue('mul_rows', products, linear if axis < 3 else angular, frame.rows(3 * slot + axis % 3, 1))
            cx.issue('sum_cols', directions.rows(axis * nv, nv), products)
        for tile in (linear, angular, products):
            cx.release(tile)
        axes = dim - 1
        edges = _pyramid_row_pair.emit(cx, directions.rows(0, nv), directions.rows(nv, axes * nv),
                                       friction.rows(5 * slot, axes))
        cx.release(directions)
        present = cx.binary('ge', cand.rows(slot, 1), 0)
        active = cx.binary('greater', margin.rows(slot, 1), dist.rows(slot, 1))
        cx.issue('mul', active, active, present)
        predicate = cx.temp(*edges.shape)
        cx.issue('fill', predicate, predicate, 1.)
        cx.issue('mul_rows', predicate, predicate, active)
        rows = dest.rows(int(layout.contact_efc_address[slot]) * nv, 2 * axes * nv)
        cx.issue('fill', rows, rows, 0.)
        cx.issue('copy_if', rows, edges, predicate)
        for tile in (edges, present, active, predicate):
            cx.release(tile)
    cx.release(roots)
    for _, _, _, table in blocks:
        cx.release(table)


def build(m, G=1):
    def make():
        cx = _conv.Context(G)
        count = make_contact_layout(m).ncon_max
        sizes = ((m.nv, 6), (m.nbody, 3), (count, 2), (count, 3), (3 * count, 3), (5 * count, 1),
                 (count, 1), (count, 1), (count, 1), (make_constraint_layout(m).nefc_max * m.nv, 1))
        inputs = [cx.temp(*size, nl.int32 if name in ('contact_geom', 'contact_cand') else nl.float32)
                  for size, name in zip(sizes, BINDING.reads, strict=True)]
        emit(cx, m, *inputs)
        shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
        target = inputs[-1].slot
        cx.instructions['DMA'] += len(inputs) + 1

        @nki.jit
        def kernel(cdof, com, geom, pos, frame, friction, cand, dist, margin, jacobian):
            tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
            for index, source in enumerate((cdof, com, geom, pos, frame, friction, cand, dist, margin, jacobian)):
                nisa.dma_copy(dst=tiles[index], src=source)
            _efc_jac.execute_ops(tiles, ops)
            output = nl.ndarray(shapes[target], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[target])
            return output

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            kernel, shapes[:len(inputs)], dtypes[:len(inputs)])

    return m.cache((__name__, G), make)
