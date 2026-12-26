# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: gather both bodies per environment; fused slot row; one resident slot selection.
"""Normal Jacobian and position of one supplied frictionless contact per environment."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.core import efc_jac as _efc_jac
from neuron_sim.constraint.contact_rows import frictionless_row_position as _frictionless_row_position, normal_contact_row as _normal_contact_row
from neuron_sim.constraint.contact_rows.normal_row_from_slot import execute_ops
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="frictionless_slot_jac_pos",
    summary="Normal Jacobian row and position of one supplied frictionless contact slot per environment.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_frictionless_slot_jac_pos', ('cdof', 'subtree_com', 'contact_geom', 'contact_pos',
                  'contact_frame', 'contact_dist', 'contact_includemargin', 'slot'), ('efc_J', 'efc_pos'))


def emit(cx, model, cdof, subtree_com, contact_geom, contact_pos, contact_frame, contact_dist,
         contact_includemargin, slot):
    """Borrow the fixed-slot tables and an active slot (or -1); return owned [nv,1] and [1,1]."""
    if slot.shape != (1, 1):
        raise ValueError('expected one physical slot per environment')
    valid = cx.binary('ge', slot, 0)
    geom, point, normal, dist, margin = _contact_sensor_gather.emit(
        cx, valid, slot, contact_geom, contact_pos, contact_frame.cols(0, 3), contact_dist, contact_includemargin)
    position, row_margin = _frictionless_row_position.emit(cx, dist, margin, valid)
    for tile in (valid, dist, margin, row_margin):
        cx.release(tile)

    world_to_body = np.stack((np.zeros_like(model.geom_bodyid), model.geom_bodyid), axis=1)
    sides = []
    for side in range(2):
        jacp, jacr = _efc_jac.emit_pair(cx, model, cdof, subtree_com, point, world_to_body,
                                        contact_cand=geom.cols(side))
        sides.append(jacp)
        cx.release(jacr)
    row = _normal_contact_row.emit(cx, *sides, normal)
    for tile in (*sides, geom, point, normal):
        cx.release(tile)
    return row, position


def build(m, G=1):
    """Standalone tensor-port wrapper for the resident emitter."""
    def make():
        cx = _conv.Context(G)
        count = make_contact_layout(m).ncon_max
        inputs = (cx.temp(m.nv, 6), cx.temp(m.nbody, 3), cx.temp(count, 2, nl.int32), cx.temp(count, 3),
                  cx.temp(count, 9), cx.temp(count, 1), cx.temp(count, 1), cx.temp(1, 1, nl.int32))
        outputs = tuple(tile.slot for tile in emit(cx, m, *inputs))
        shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
        cx.instructions['DMA'] += len(inputs) + len(outputs)

        @nki.jit
        def kernel(cdof, subtree_com, contact_geom, contact_pos, contact_frame, contact_dist,
                   contact_includemargin, slot):
            tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
            for index, source in enumerate((cdof, subtree_com, contact_geom, contact_pos, contact_frame,
                                            contact_dist, contact_includemargin, slot)):
                nisa.dma_copy(dst=tiles[index], src=source)
            execute_ops(tiles, ops)
            fields = []
            for index in outputs:
                field = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
                nisa.dma_copy(dst=field, src=tiles[index])
                fields.append(field)
            return tuple(fields)

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            kernel, shapes[:len(inputs)], dtypes[:len(inputs)])

    return m.cache((__name__, G), make)
