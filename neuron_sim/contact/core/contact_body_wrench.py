# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
"""Contact-only mj_rnePostConstraint on caller-owned Context tiles."""

from itertools import groupby

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="contact_body_wrench",
    summary="Accumulate contact forces into the external wrench of each body about its root centre of mass.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_contact_body_wrench', ('local_force', 'contact_frame', 'contact_pos', 'contact_geom',
                                           'contact_cand', 'efc_active', 'subtree_com'), ('cfrc_ext',))


def _accumulate(cx, target, delta, mask, op):
    updated = cx.binary(op, target, delta)
    for col in range(target.shape[1]):
        cx.issue('copy_if', target.cols(col), updated.cols(col), mask)
    cx.release(updated)


def emit(cx, model, local_force, contact_frame, contact_pos, contact_geom, contact_cand, efc_active, subtree_com):
    """Borrow slot rows (6,9,3,2,1), active rows (1), body COMs (3); return owned body rows (6).

    The frame is row-major, geom and candidate IDs are signed, and active flags are 0/1.
    No input is consumed. Output is world torque:force about each body's root COM.
    """
    result = cx.temp(model.nbody, 6)
    cx.issue('fill', result, result, 0.)
    runs = []
    start = 0
    for body, members in groupby(model.geom_bodyid):
        stop = start + sum(1 for _ in members)
        if body:
            runs.append((int(body), start, stop - 1))
        start = stop
    for slot, address in enumerate(make_constraint_layout(model).contact_efc_address):
        if address < 0:
            continue
        geoms = contact_geom.rows(slot, 1)
        valid = cx.binary('ge', contact_cand.rows(slot, 1), 0)
        cx.issue('mul', valid, valid, efc_active.rows(int(address), 1))
        for side in range(2):
            present = cx.binary('ge', geoms.cols(side), 0)
            cx.issue('mul', valid, valid, present)
            cx.release(present)
        frame, local = contact_frame.rows(slot, 1), local_force.rows(slot, 1)
        force = _math.emit_mat_t_vec(cx, frame, local.cols(0, 3))
        torque = _math.emit_mat_t_vec(cx, frame, local.cols(3, 3))
        for body, first, last in runs:
            root = int(model.body_rootid[body])
            arm = cx.binary('sub', contact_pos.rows(slot, 1), subtree_com.rows(root, 1))
            moment = _math.emit_cross(cx, arm, force)
            cx.release(arm)
            cx.issue('add', moment, torque, moment)
            target = result.rows(body, 1)
            for side, op in enumerate(('sub', 'add')):
                geom = geoms.cols(side)
                lower, upper = cx.binary('ge', geom, first), cx.binary('le', geom, last)
                cx.issue('mul', lower, lower, upper)
                cx.release(upper)
                cx.issue('mul', lower, lower, valid)
                _accumulate(cx, target.cols(0, 3), moment, lower, op)
                _accumulate(cx, target.cols(3, 3), force, lower, op)
                cx.release(lower)
            cx.release(moment)
        _math._release(cx, force, torque, valid)
    return result


def build(model, G=1):
    """Standalone tensor ports for measurement; fused callers use emit directly."""
    layout = make_constraint_layout(model)
    count = len(layout.contact_efc_address)
    cx = _conv.Context(G)
    reads = BINDING.reads
    sizes = [(count, width) for width in (6, 9, 3, 2, 1)] + [(layout.nefc_max, 1), (model.nbody, 3)]
    if not any(address >= 0 for address in layout.contact_efc_address):
        reads, sizes = reads[-1:], sizes[-1:]
    integer = {'contact_geom', 'contact_cand', 'efc_active'}
    inputs = [cx.temp(*size, nl.int32 if name in integer else nl.float32)
              for name, size in zip(reads, sizes, strict=True)]
    dst = emit(cx, model, *([None] * (7 - len(reads)) + inputs)).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ports = len(inputs)
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(first, second=None, third=None, fourth=None, fifth=None, sixth=None, seventh=None):
        sources = (first, second, third, fourth, fifth, sixth, seventh)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ports):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dst])
        return output

    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, shapes[:ports],
                        tuple(np.int32 if name in integer else np.float32 for name in reads))
