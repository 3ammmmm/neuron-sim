"""Static velocity sensor groups; all per-environment arithmetic stays in SBUF."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.sensors.core.sensor import kernel as _sensor
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.core.sensor_vel_frame.static import BINDING, plan
from neuron_sim.types import DisableBit, EnableBit, SensorType


@dataclass(frozen=True)
class _Frame:
    kind: int
    index: int
    moving: bool
    pos: str
    mat: str


def _frames(groups, kinds):
    return {int(row): _Frame(int(kinds[row]), int(index), bool(mobile), pos, mat)
            for rows, ids, _, _, moving, pos, mat in groups
            for row, index, mobile in zip(rows, ids, moving, strict=True)}


def _groups(model):
    if model.opt.disableflags & DisableBit.SENSOR:
        return
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("sensor_vel_frame: enableflags SLEEP")
    for kind in BINDING.sensor_types:
        sensors = table(model, (kind,), 2)
        if not len(sensors.sensor_id):
            continue
        objects, rows, references = plan(model, sensors)
        frames = _frames(objects, sensors.sensor_objtype)
        refs = _frames(references, sensors.sensor_reftype[rows])
        by_row = {int(row): refs[index] for index, row in enumerate(rows)}
        yield kind, sensors, tuple((frames[row], by_row.get(row)) for row in range(len(frames)))


def _read_fields(groups):
    names = {'sensordata'}
    for kind, _, pairs in groups:
        for obj, ref in pairs:
            for frame in (obj, ref):
                if frame is not None and frame.moving:
                    names.update((frame.pos, 'cvel', 'subtree_com'))
            if kind in (SensorType.VELOCIMETER, SensorType.GYRO):
                names.add(obj.mat)
            if ref is not None:
                names.add(ref.mat)
                if kind == SensorType.FRAMELINVEL:
                    names.update((obj.pos, ref.pos))
    return tuple(name for name in BINDING.reads if name in names)


def _emit_row(cx, model, kind, obj, ref, packed, row):
    motion = _sensor.emit_object_velocity(cx, model, obj.kind, obj.index)
    col = 3 if kind in (SensorType.VELOCIMETER, SensorType.FRAMELINVEL) else 0
    value = motion.cols(col, 3)
    owned = [motion]
    basis = obj if kind in (SensorType.VELOCIMETER, SensorType.GYRO) else ref
    if ref is not None:
        other = _sensor.emit_object_velocity(cx, model, ref.kind, ref.index)
        value = cx.binary('sub', value, other.cols(col, 3))
        owned.append(value)
        if kind == SensorType.FRAMELINVEL:
            offset = cx.binary('sub', cx.fields[obj.pos].rows(obj.index, 1), cx.fields[ref.pos].rows(ref.index, 1))
            correction = _math.emit_cross(cx, offset, other.cols(0, 3))
            cx.issue('add', value, value, correction)
            cx.release(correction)
            cx.release(offset)
        cx.release(other)
    if basis is not None:
        value = _math.emit_mat_t_vec(cx, cx.fields[basis.mat].rows(basis.index, 1), value)
        owned.append(value)
    for component in range(3):
        cx.issue('copy', packed.rows(3 * row + component, 1), value.cols(component))
    for tile in owned:
        cx.release(tile)


def emit(cx, model, constants=None):
    for kind, sensors, pairs in _groups(model):
        packed = cx.temp(len(sensors.address), 1)
        for row, (obj, ref) in enumerate(pairs):
            _emit_row(cx, model, kind, obj, ref, packed, row)
        _sensor.emit_cutoff(cx, sensors, packed)
        _sensor.emit_put(cx, sensors, packed)
        cx.release(packed)


def _build(model, group):
    cx = _conv.Context(group)
    names = _read_fields(_groups(model)) if model.nsensordata else ('xpos',)
    specs = layout.table(model)
    for name in names:
        _, _, rows, *tail = layout.tile_shape(specs[name], model, group)
        cx.fields[name] = cx.temp(rows, prod(tail))
    emit(cx, model)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    count = len(names)
    cx.instructions['DMA'] += count + 1

    @nki.jit
    def velocity_sensors(field0, field1=None, field2=None, field3=None, field4=None, field5=None, field6=None,
                         field7=None, field8=None, field9=None, field10=None, field11=None, field12=None):
        inputs = (field0, field1, field2, field3, field4, field5, field6, field7, field8, field9,
                  field10, field11, field12)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[0], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[0])
        return result

    return _sensor._WritebackKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                                    velocity_sensors, shapes[:count], input_names=names, output_names=names[:1])


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
