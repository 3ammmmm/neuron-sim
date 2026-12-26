# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: fused slot row.
"""One frictionless row from a per-environment physical contact slot."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.core import efc_jac as _efc_jac
from neuron_sim.constraint.contact_rows import normal_contact_row as _normal_contact_row
from neuron_sim.types import Binding
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="normal_row_from_slot",
    summary="One frictionless contact row from a per-environment physical contact slot.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_normal_row_from_slot', ('cdof', 'subtree_com', 'contact_geom', 'contact_pos',
                                            'contact_frame', 'slot'), ('normal_row',))


def emit(cx, model, cdof, subtree_com, contact_geom, contact_pos, contact_frame, slot):
    """Borrow resident fields and one active slot ID (or -1); return owned [nv,1]."""
    if slot.shape != (1, 1) or (contact_geom.shape[1], contact_pos.shape[1], contact_frame.shape[1]) != (2, 3, 9):
        raise ValueError('expected one slot selector and geom/point/frame records')
    valid = cx.binary('ge', slot, 0)
    geoms, point, normal = _contact_sensor_gather.emit(cx, valid, slot, contact_geom, contact_pos,
                                                      contact_frame.cols(0, 3))
    cx.release(valid)
    world_to_body = np.stack((np.zeros_like(model.geom_bodyid), model.geom_bodyid), axis=1)
    sides = []
    for side in range(2):
        jacp, jacr = _efc_jac.emit_pair(cx, model, cdof, subtree_com, point, world_to_body,
                                        contact_cand=geoms.cols(side))
        cx.release(jacr)
        sides.append(jacp)
    row = _normal_contact_row.emit(cx, *sides, normal)
    for tile in (*sides, geoms, point, normal):
        cx.release(tile)
    return row


def execute_ops(slots, ops):
    _contact_sensor_gather.execute_ops(slots, ops, lower=_efc_jac.execute_ops)


def build(m, G=1):
    """Standalone tensor-port wrapper; use emit when fused with a caller."""
    def make():
        count = make_contact_layout(m).ncon_max
        cx = _conv.Context(G)
        inputs = (cx.temp(m.nv, 6), cx.temp(m.nbody, 3), cx.temp(count, 2, nl.int32),
                  cx.temp(count, 3), cx.temp(count, 9), cx.temp(1, 1, nl.int32))
        result = emit(cx, m, *inputs).slot
        shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
        cx.instructions['DMA'] += len(inputs) + 1

        @nki.jit
        def kernel(cdof, subtree_com, contact_geom, contact_pos, contact_frame, slot):
            tiles = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
            for index, source in enumerate((cdof, subtree_com, contact_geom, contact_pos, contact_frame, slot)):
                nisa.dma_copy(dst=tiles[index], src=source)
            execute_ops(tiles, ops)
            output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[result])
            return output

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            kernel, shapes[:len(inputs)], dtypes[:len(inputs)])

    return m.cache((__name__, G), make)
