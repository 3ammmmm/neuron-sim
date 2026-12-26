"""Velocity-stage sensor gathers and partial writeback on resident SBUF tiles."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.sensors.core.sensor import kernel as _sensor
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.core.sensor_vel_scalar.static import BINDING, gather
from neuron_sim.types import DisableBit


def _groups(model):
    if not model.opt.disableflags & DisableBit.SENSOR:
        for kind in BINDING.sensor_types:
            layout = table(model, (kind,), 2)
            if len(layout.address):
                yield layout, *gather(model, kind)


def emit(cx, model, constants):
    for layout, field, indices in _groups(model):
        source = cx.fields[field]
        if len(indices) == 1:
            packed = _conv.gather_static(cx, source, indices[0])
        else:
            packed = cx.temp(len(layout.address), 1)
            for dest, (body, component) in enumerate(zip(*indices, strict=True)):
                cx.issue('copy', packed.rows(dest, 1), source.rows(int(body), 1).cols(int(component)))
        _sensor.emit_cutoff(cx, layout, packed)
        _sensor.emit_put(cx, layout, packed)
        cx.release(packed)


def _build(model, group):
    cx = _conv.Context(group)
    sources = {field for _, field, _ in _groups(model)}
    if not sources:
        inputs = BINDING.writes if model.nsensordata else ()
        shapes = ((128, group, model.nsensordata, 1),) if inputs else ()

        @nki.jit
        def empty(data=None):
            return data if inputs else ()

        return _sensor._WritebackKernel(BINDING.segment, BINDING.reads, BINDING.writes, group,
                                        cx.instructions, cx.peak, empty, shapes, input_names=inputs,
                                        output_names=inputs)

    sizes = ((model.nv, 1), (model.ntendon, 1), (model.nout, 1),
             (model.nbody, 3), (model.nbody, 3), (model.nsensordata, 1))
    for field, size in zip(BINDING.reads, sizes, strict=True):
        if field in sources or (field == 'sensordata' and model.nsensordata):
            cx.fields[field] = cx.temp(*size)
    inputs = tuple(cx.fields)
    emit(cx, model, {})
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    target = cx.fields['sensordata'].slot
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def kernel(first, second=None, third=None, fourth=None, fifth=None, sixth=None):
        args = (first, second, third, fourth, fifth, sixth)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[target], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[target])
        return result

    return _sensor._WritebackKernel(BINDING.segment, BINDING.reads, BINDING.writes, group,
                                    cx.instructions, cx.peak, kernel, shapes[:len(inputs)], input_names=inputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
