# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: fixed rows and explicit environment axis.
"""NKI port of the pyramid slot finish: finish paired pyramid rows using their physical slot IDs."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core import constraint_finish as finish
from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, ConstraintType

OPERATOR = Operator(
    name="pyramid_slot_finish",
    summary="Finish paired pyramid contact rows using the solver parameters of their physical slots.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('pyramid_slot_finish', (*finish.BINDING.reads, 'efc_type', 'efc_id',
                  'contact_solref', 'contact_solimp'), finish.BINDING.writes)


def emit(cx, model):
    """Borrow cx.fields, including both runtime slot tables. Write only D and aref."""
    fields = cx.fields
    if not fields['efc_D'].shape[0] or not fields['contact_solref'].shape[0]:
        finish.emit(cx, model)
        return

    kind = int(ConstraintType.CONTACT_PYRAMIDAL)
    lower = cx.binary('ge', fields['efc_type'], kind)
    upper = cx.binary('le', fields['efc_type'], kind)
    pyramid = cx.binary('mul', lower, upper)
    target = cx.select(fields['efc_active'], pyramid, 0.)
    for tile in (lower, upper, pyramid):
        cx.release(tile)
    ref, imp = gather.emit(cx, target, fields['efc_id'], fields['contact_solref'], fields['contact_solimp'])
    other = cx.binary('le', target, 0.)
    cx.release(target)
    for name, records in (('efc_solref', ref), ('efc_solimp', imp)):
        for component in range(records.shape[1]):
            cx.issue('copy_if', records.cols(component), fields[name].cols(component), other)
    cx.release(other)
    cx.fields = dict(fields, efc_solref=ref, efc_solimp=imp)
    try:
        finish.emit(cx, model)
    finally:
        cx.fields = fields
    cx.release(ref)
    cx.release(imp)


def execute_ops(slots, ops, lower=finish.execute_ops):
    gather.execute_ops(slots, ops, lower)


def build(model, G=1):
    """Standalone measurement wrapper; fusion uses emit instead."""
    layout = make_constraint_layout(model)
    rows = layout.nefc_max
    count = len(layout.contact_efc_address)
    if not rows or not count:
        kernel = finish.build(model, G)
        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, kernel.instructions,
                            kernel.sbuf_peak, kernel.function, kernel.shapes, kernel.dtypes,
                            kernel.input_names, kernel.output_names)

    cx = _conv.Context(G)
    inputs = (*BINDING.reads[2:], *(('qvel', 'efc_J') if model.nv else ()))
    widths = {'qvel': 1, 'efc_J': model.nv, 'contact_solref': 2, 'efc_solref': 2,
              'contact_solimp': 5, 'efc_solimp': 5}
    for name in (*inputs, *BINDING.writes):
        length = count if name.startswith('contact_') else model.nv if name == 'qvel' else rows
        dtype = nl.int32 if name in ('efc_type', 'efc_id', 'efc_active') else nl.float32
        cx.fields[name] = cx.temp(length, widths.get(name, 1), dtype)
    emit(cx, model)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(destinations)

    @nki.jit
    def kernel(pos, margin, pos_imp, weight, row_ref, row_imp, active, kind, slot, slot_ref, slot_imp,
               qvel=None, jac=None):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (pos, margin, pos_imp, weight, row_ref, row_imp, active, kind, slot, slot_ref, slot_imp)
        if qvel is not None:
            args = (*args, qvel, jac)
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        execute_ops(slots, ops)
        outputs = []
        for dest in destinations:
            out = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[dest])
            outputs.append(out)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)], tuple(np.dtype(dtype) for dtype in types[:len(inputs)]), inputs)
