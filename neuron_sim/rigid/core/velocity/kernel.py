"""Per-environment transmission velocities, reduced over degrees of freedom."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv
from neuron_sim.rigid.core.velocity.static import BINDING
from neuron_sim.types import DisableBit


def emit(cx, model, constants):
    for rows, matrix, output, enabled in (
        (model.ntendon, "ten_J", "ten_velocity", True),
        (model.nout, "actuator_moment", "actuator_velocity", not model.opt.disableflags & DisableBit.ACTUATION),
    ):
        if not rows:
            continue
        dst = cx.fields[output]
        if enabled and model.nv:
            product = cx.temp(rows, model.nv)
            cx.issue("mul_rows", product, cx.fields[matrix], cx.fields["qvel"])
            cx.issue("sum_cols", dst, product)
            cx.release(product)
        else:
            cx.issue("fill", dst, dst, 0.)


def _build(model, group):
    cx = conv.Context(group)
    active_rows = 0 if model.opt.disableflags & DisableBit.ACTUATION else model.nout
    input_rows = (int(bool(model.ntendon or active_rows)), model.ntendon, active_rows)
    for name, rows in zip(BINDING.reads, input_rows, strict=True):
        if rows and model.nv:
            cx.fields[name] = cx.temp(rows, model.nv)
    inputs = tuple(cx.fields)
    for name, rows in zip(BINDING.writes, (model.ntendon, model.nout), strict=True):
        if rows:
            cx.fields[name] = cx.temp(rows, 1)
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    emit(cx, model, {})
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    cx.instructions["DMA"] += len(inputs) + len(outputs)
    input_shapes = tuple((128, group, model.nv) if name == "qvel" else shapes[cx.fields[name].slot]
                         for name in inputs)

    @nki.jit
    def velocity_kernel(first=None, second=None, third=None):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (first, second, third)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=fields[index].reshape(shapes[index]))
        conv.execute_ops(slots, ops)
        results = []
        for index in destinations:
            result = nl.ndarray(shapes[index][:3], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index].reshape(shapes[index][:3]))
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                       velocity_kernel, input_shapes, input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
