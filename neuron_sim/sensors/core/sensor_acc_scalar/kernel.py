"""Acceleration-stage force sensors on resident scalar rows."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.sensors.core.sensor import kernel as _sensor
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.core.sensor_acc_scalar.static import BINDING, indices
from neuron_sim.types import DisableBit, SensorType


def _groups(model):
    if model.opt.disableflags & DisableBit.SENSOR:
        return
    for kind in BINDING.sensor_types:
        layout = table(model, (kind,), 3)
        if len(layout.address):
            field = 'qfrc_actuator' if kind == SensorType.JOINTACTFRC else 'actuator_force'
            yield kind, field, layout, *indices(model, kind)


def emit(cx, model, constants):
    for kind, field, layout, source, destination in _groups(model):
        if kind == SensorType.TENDONACTFRC:
            values = cx.temp(len(layout.address), 1)
            cx.issue('fill', values, values, 0.)
            if len(source):
                forces = _conv.gather_static(cx, cx.fields[field], source)
                _conv.scatter_add_static(cx, values, destination, forces)
                cx.release(forces)
        else:
            values = _conv.gather_static(cx, cx.fields[field], source)
        _sensor.emit_cutoff(cx, layout, values)
        _sensor.emit_put(cx, layout, values)
        cx.release(values)


def _build(model, group):
    cx = _conv.Context(group)
    needed = {field for _, field, _, source, _ in _groups(model) if len(source)}
    if model.nsensordata:
        needed.add('sensordata')
    for name, rows in zip(BINDING.reads, (model.nout, model.nv, model.nsensordata), strict=True):
        if name in needed:
            cx.fields[name] = cx.temp(rows, 1)
    inputs = tuple(cx.fields)
    emit(cx, model, {})
    if model.nsensordata:
        output = cx.fields['sensordata'].slot
    else:
        carrier = cx.temp(1, 1)
        cx.issue('fill', carrier, carrier, 0.)
        output = carrier.slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def force_sensors(first=None, second=None, third=None):
        args = (first, second, third)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return _sensor._WritebackKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                                    cx.peak, force_sensors, shapes[:len(inputs)], input_names=inputs,
                                    output_names=BINDING.writes if model.nsensordata else ('_empty',))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
