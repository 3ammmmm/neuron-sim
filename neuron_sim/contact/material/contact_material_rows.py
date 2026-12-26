"""Apply a normal speed floor once, after the ordinary soft constraint assembly."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.material import contact_material_dispatch
from neuron_sim.contact.material.material_response_step.static import RESPONSE as BINDING
from neuron_sim.contact.material.material_response_step.static import destinations, rule
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout

OPERATOR = Operator(
    name="contact_material_rows",
    summary="Apply a normal speed floor once, after the ordinary soft constraint assembly.",
    reference=(),
    kernel=("build", "emit", "apply_response", "assemble"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)


def emit(cx, model):
    rows, slots, partners = destinations(model)
    fields = cx.fields
    velocity = _conv.gather_static(cx, fields['normal_velocity'], slots)
    target = _conv.gather_static(cx, fields['restitution_target'], slots)
    required = cx.binary('sub', target, velocity)
    cx.release(velocity)
    cx.issue('scale', required, required, float(1 / np.float32(model.opt.timestep)))
    zero = cx.temp(*target.shape)
    cx.issue('fill', zero, zero, 0.)
    enabled = cx.binary('greater', target, zero)
    cx.release(zero)
    cx.release(target)
    soft = _conv.gather_static(cx, fields['efc_aref'], rows)
    normal = _conv.gather_static(cx, fields['efc_aref'], partners)
    half = cx.binary('scale', soft, .5)
    cx.issue('scale', normal, normal, .5)
    cx.issue('add', normal, half, normal)
    cx.release(half)
    higher = cx.binary('greater', required, normal)
    cx.issue('mul', enabled, enabled, higher)
    cx.release(higher)
    tangent = cx.binary('sub', soft, normal)
    cx.release(normal)
    cx.issue('add', required, required, tangent)
    cx.release(tangent)
    cx.issue('copy_if', soft, required, enabled)
    cx.release(required)
    cx.release(enabled)
    result = cx.binary('copy', fields['efc_aref'])
    for start, row, count in _conv._runs(rows):
        cx.issue('copy_if', result.rows(row, count), soft.rows(start, count), fields['efc_active'].rows(row, count))
    cx.release(soft)
    return result


def _build(model, group):
    cx = _conv.Context(group)
    if rule(model) is None or not len(destinations(model)[0]):
        return _conv.Schedule(())
    contacts = make_contact_layout(model).ncon_max
    rows = make_constraint_layout(model).nefc_max
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(rows if name.startswith('efc_') else contacts, 1,
                                  nl.int32 if name == 'efc_active' else nl.float32)
    result = emit(cx, model).slot
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + 1
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(velocity, target, active, aref):
        args = (velocity, target, active, aref)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:inputs], tuple(np.dtype(dtype) for dtype in types[:inputs]))


def build(model, G=1):
    return model.cache((__name__, G), lambda: _build(model, G))


def apply_response(model, data):
    return _conv.run_segment(model, data, 'contact_material_rows')[0]


def assemble(model, data):
    current = contact_material_dispatch.run(model, data)
    soft, _ = _conv.run_segment(model, current, 'constraint_assemble')
    return apply_response(model, soft)
