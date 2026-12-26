# Copyright 2025 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
"""Accumulate solved fixed-slot contacts without merging points of a pair."""
# Adapted from mujoco/mjx/_src/support.py and engine_core_{util,smooth}.c (MuJoCo 4.1.0).

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench import kernel as contact
from neuron_sim.types import Binding, ConeType

OPERATOR = Operator(
    name="double_contact_body_wrench",
    summary="Accumulate solved fixed-slot contacts without merging points of a pair.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

BINDING = Binding('double_contact_body_wrench', contact.BINDING.reads, contact.BINDING.writes)


def emit(cx, model, efc_force, contact_friction, contact_adhesion, contact_frame, contact_pos,
         contact_geom, contact_cand, efc_active, subtree_com):
    """Borrow fixed-layout tiles; return owned world torque:force about each root COM."""
    rows = cx.select(efc_active, efc_force, 0.) if efc_force is not None else None
    result = contact.emit(cx, model, rows, contact_friction, contact_adhesion, contact_frame,
                          contact_pos, contact_geom, contact_cand, efc_active, subtree_com)
    if rows is not None:
        cx.release(rows)
    return result


def build(model, G=1):
    return model.cache((__name__, G), lambda: _build(model, G))


def _build(model, group):
    layout = make_constraint_layout(model)
    count = len(layout.contact_efc_address)
    sizes = [(layout.nefc_max, 1), *((count, width) for width in (5, 1, 9, 3, 2, 1)),
             (layout.nefc_max, 1), (model.nbody, 3)]
    integer = {'contact_geom', 'contact_cand', 'efc_active'}
    cx = _conv.Context(group)
    dims = make_contact_layout(model).contact_dim
    active_dims = [dim for address, dim in zip(layout.contact_efc_address, dims, strict=True) if address >= 0]
    friction = model.opt.cone == ConeType.PYRAMIDAL and any(dim > 1 for dim in active_dims)
    inputs = {name: cx.temp(*size, nl.int32 if name in integer else nl.float32)
              for name, size in zip(BINDING.reads, sizes, strict=True)
              if name == 'subtree_com' or (active_dims and (name != 'contact_friction' or friction))}
    reads = tuple(inputs)
    dest = emit(cx, model, *(inputs.get(name) for name in BINDING.reads)).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ports = len(reads)
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(first, second=None, third=None, fourth=None, fifth=None, sixth=None, seventh=None,
               eighth=None, ninth=None):
        sources = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ports):
            nisa.dma_copy(dst=tiles[index], src=sources[index])
        _conv.execute_ops(tiles, ops)
        output = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[dest])
        return output

    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        shapes[:ports], tuple(np.int32 if name in integer else np.float32 for name in reads))
