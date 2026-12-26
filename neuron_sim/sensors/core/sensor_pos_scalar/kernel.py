"""Static position sensor groups writing into resident sensordata."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.sensors.core.sensor import kernel as _sensor
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.core.sensor_pos_scalar.static import BINDING, indices
from neuron_sim.types import DisableBit, SensorType

_SOURCE = {
    SensorType.JOINTPOS: 'qpos', SensorType.BALLQUAT: 'qpos', SensorType.TENDONPOS: 'ten_length',
    SensorType.ACTUATORPOS: 'actuator_length', SensorType.CLOCK: 'time', SensorType.SUBTREECOM: 'subtree_com',
}


def _groups(model):
    if not model.opt.disableflags & DisableBit.SENSOR:
        for kind in BINDING.sensor_types:
            layout = table(model, (kind,), 1)
            if len(layout.address):
                yield kind, layout


def _pack(cx, vectors):
    rows, width = vectors.shape
    packed = cx.temp(rows * width, 1)
    for row in range(rows):
        for col in range(width):
            cx.issue('copy', packed.rows(row * width + col, 1), vectors.rows(row, 1).cols(col))
    return packed


def emit(cx, model, constants=()):
    for kind, layout in _groups(model):
        source = cx.fields[_SOURCE[kind]]
        if kind == SensorType.BALLQUAT:
            quat = cx.temp(len(layout.sensor_id), 4)
            for row, quartet in enumerate(indices(model, layout).reshape(-1, 4)):
                for col, address in enumerate(quartet):
                    cx.issue('copy', quat.rows(row, 1).cols(col), source.rows(int(address), 1))
            unit = _math._normalize_quat(cx, quat)
            cx.release(quat)
            values = _pack(cx, unit)
            cx.release(unit)
        elif kind == SensorType.SUBTREECOM:
            vectors = _conv.gather_static(cx, source, layout.sensor_objid)
            values = _pack(cx, vectors)
            cx.release(vectors)
        else:
            if kind == SensorType.TENDONPOS:
                addresses = layout.sensor_objid
            elif kind == SensorType.CLOCK:
                addresses = (0,) * len(layout.address)
            else:
                addresses = indices(model, layout)
            values = _conv.gather_static(cx, source, addresses)
        _sensor.emit_cutoff(cx, layout, values)
        _sensor.emit_put(cx, layout, values)
        cx.release(values)


def _build(model, group):
    cx = _conv.Context(group)
    active = {_SOURCE[kind] for kind, _ in _groups(model)}
    if not active:
        @nki.jit
        def identity(buffer):
            return buffer

        reads = ('sensordata',) if model.nsensordata else ('time',)
        shapes = ((128, group, max(1, model.nsensordata)),)
        return _sensor._WritebackKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                                        cx.peak, identity, shapes, input_names=reads, output_names=reads)

    sizes = ((model.nq, 1), (model.ntendon, 1), (model.nout, 1), (1, 1), (model.nbody, 3), (model.nsensordata, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        if name in active or name == 'sensordata':
            cx.fields[name] = cx.temp(*size)
    reads = tuple(cx.fields)
    emit(cx, model)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    target = cx.fields['sensordata'].slot
    out_shape = shapes[target][:3]
    cx.instructions['DMA'] += len(reads) + 1

    @nki.jit
    def position_sensors(first=None, second=None, third=None, fourth=None, fifth=None, sixth=None):
        args = (first, second, third, fourth, fifth, sixth)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(out_shape, nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[target].reshape(out_shape))
        return result

    return _sensor._WritebackKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                                    cx.peak, position_sensors, shapes[:len(reads)], input_names=reads)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
