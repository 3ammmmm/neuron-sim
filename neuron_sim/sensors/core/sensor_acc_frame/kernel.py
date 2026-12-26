"""Acceleration-stage frame sensors on resident environment-partitioned tiles."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.sensors.core.sensor import kernel as _sensor
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.core.sensor_acc_frame.static import BINDING, SENSOR_TYPES, plan
from neuron_sim.types import DisableBit, EnableBit, SensorType


def _groups(model):
    if model.opt.disableflags & DisableBit.SENSOR:
        return
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError('sensor_acc_frame: enableflags SLEEP')
    for kind in SENSOR_TYPES:
        layout = table(model, (kind,), 3)
        if len(layout.address):
            yield kind, layout, plan(model, layout)


def _reading(cx, model, kind, objtype, objid, body, root, position):
    if kind == SensorType.FRAMEANGACC:
        return cx.binary('copy', cx.fields['cacc'].rows(body, 1).cols(0, 3))
    if kind in (SensorType.FORCE, SensorType.TORQUE):
        wrench = cx.fields['cfrc_int'].rows(body, 1)
        vector = wrench.cols(3, 3)
        if kind == SensorType.TORQUE:
            offset = cx.binary('sub', cx.fields[position].rows(objid, 1), cx.fields['subtree_com'].rows(root, 1))
            shifted = _math.emit_cross(cx, offset, vector)
            cx.release(offset)
            cx.issue('sub', shifted, wrench.cols(0, 3), shifted)
            vector = shifted
        result = _math.emit_mat_t_vec(cx, cx.fields['site_xmat'].rows(objid, 1), vector)
        if kind == SensorType.TORQUE:
            cx.release(shifted)
        return result
    motion = _sensor.emit_object_acceleration(cx, model, objtype, objid)
    linear = motion.cols(3, 3)
    result = (_math.emit_mat_t_vec(cx, cx.fields['site_xmat'].rows(objid, 1), linear)
              if kind == SensorType.ACCELEROMETER else cx.binary('copy', linear))
    cx.release(motion)
    return result


def emit(cx, model, constants):
    for kind, layout, groups in _groups(model):
        packed = cx.temp(len(layout.address), 1)
        for indices, ids, bodies, roots, _, position in groups:
            for index, objid, body, root in zip(indices, ids, bodies, roots, strict=True):
                value = _reading(cx, model, kind, int(layout.sensor_objtype[index]), int(objid),
                                 int(body), int(root), position)
                for component in range(3):
                    cx.issue('copy', packed.rows(3 * int(index) + component, 1), value.cols(component))
                cx.release(value)
        _sensor.emit_cutoff(cx, layout, packed)
        _sensor.emit_put(cx, layout, packed)
        cx.release(packed)


def _build(model, group):
    required = set()
    for kind, _, groups in _groups(model):
        required.add('sensordata')
        if kind in (SensorType.ACCELEROMETER, SensorType.FORCE, SensorType.TORQUE):
            required.add('site_xmat')
        required.add('cfrc_int' if kind in (SensorType.FORCE, SensorType.TORQUE) else 'cacc')
        for _, _, _, _, moving, position in groups:
            if kind not in (SensorType.FORCE, SensorType.FRAMEANGACC):
                required.update((position, 'subtree_com'))
            if kind in (SensorType.ACCELEROMETER, SensorType.FRAMELINACC) and moving.any():
                required.add('cvel')
    cx = _conv.Context(group)
    names = tuple(name for name in BINDING.reads if name in required)
    dimensions = {'sensordata': (model.nsensordata, 1), 'site_xmat': (model.nsite, 9),
                  'site_xpos': (model.nsite, 3), 'geom_xpos': (model.ngeom, 3), 'cam_xpos': (model.ncam, 3)}
    for name in names:
        rows, width = dimensions.get(name, (model.nbody, 6 if name in ('cvel', 'cacc', 'cfrc_int') else 3))
        cx.fields[name] = cx.temp(rows, width)
    emit(cx, model, {})
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    inputs = shapes[:len(names)]
    if not names:
        name = 'sensordata' if model.nsensordata else 'xpos'
        rows, width = dimensions.get(name, (model.nbody, 3))
        shape = (128, group, rows, width)

        @nki.jit
        def unchanged(data):
            out = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=data)
            return out

        cx.instructions['DMA'] += 1
        return _sensor._WritebackKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                                        cx.peak, unchanged, (shape,), input_names=(name,), output_names=(name,))
    cx.instructions['DMA'] += len(names) + 1

    @nki.jit
    def sensor_kernel(data, field1=None, field2=None, field3=None, field4=None, field5=None,
                      field6=None, field7=None, field8=None, field9=None, field10=None):
        args = (data, field1, field2, field3, field4, field5, field6, field7, field8, field9, field10)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        out = nl.ndarray(inputs[0], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[0])
        return out

    return _sensor._WritebackKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                                    cx.peak, sensor_kernel, inputs, input_names=names, output_names=BINDING.writes)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
