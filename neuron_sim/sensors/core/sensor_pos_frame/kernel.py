"""Position-stage frame measurements on resident float32 environment tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.sensors.core.sensor import kernel as _sensor
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.sensors.core.sensor_pos_frame.static import BINDING as BINDING
from neuron_sim.sensors.core.sensor_pos_frame.static import groups
from neuron_sim.types import DisableBit, ObjType, SensorType


def _split(cx, value):
    """Decompose a binary32 significand into two exactly representable parts."""
    high = cx.binary('mask_bits', value, 0xfffff000)
    return high, cx.binary('sub', value, high)


def _divide(cx, numerator, inverse, high_depth, low_depth):
    """Correct the reciprocal product before a nearly cancelling pixel offset."""
    quotient = cx.binary('mul', numerator, inverse)
    high, low = _split(cx, quotient)
    product = cx.binary('mul', high, high_depth)
    residual = cx.binary('sub', numerator, product)
    for left, right in ((high, low_depth), (low, high_depth), (low, low_depth)):
        cx.issue('mul', product, left, right)
        cx.issue('sub', residual, residual, product)
    cx.issue('mul', residual, residual, inverse)
    candidate = cx.binary('add', quotient, residual)
    magnitude = cx.binary('abs', quotient)
    finite = cx.binary('le', magnitude, float(np.finfo(np.float32).max))
    cx.issue('copy_if', quotient, candidate, finite)
    for tile in (high, low, product, residual, candidate, magnitude, finite):
        cx.release(tile)
    return quotient


def _projection(cx, group, index, site, camera):
    origin = cx.fields['cam_xpos'].rows(camera, 1)
    relative = cx.binary('sub', cx.fields['site_xpos'].rows(site, 1), origin)
    point = _math.emit_mat_t_vec(cx, cx.fields['cam_xmat'].rows(camera, 1), relative)
    cx.release(relative)
    depth = point.cols(2)
    negative = cx.binary('lt', depth, 0.)
    lower = cx.binary('fill', depth, -1e-15)
    limit = cx.select(negative, lower, 1e-15)
    cx.release(negative)
    cx.release(lower)
    magnitude = cx.binary('abs', depth)
    small = cx.binary('lt', magnitude, 1e-15)
    denominator = cx.select(small, limit, depth)
    for tile in (small, magnitude, limit):
        cx.release(tile)
    inverse = emit_recip(cx, denominator)
    high_depth, low_depth = _split(cx, denominator)
    cx.release(denominator)
    pixels = cx.temp(1, 2)
    for axis, sign in enumerate((-1., 1.)):
        pixel = pixels.cols(axis)
        ratio = _divide(cx, point.cols(axis), inverse, high_depth, low_depth)
        cx.issue('scale', pixel, ratio, sign * float(group.focal[index, axis]))
        cx.release(ratio)
        cx.issue('offset', pixel, pixel, float(group.center[index, axis]))
    cx.release(inverse)
    cx.release(high_depth)
    cx.release(low_depth)
    cx.release(point)
    return pixels


def _pose(cx, model, group, index, referenced):
    layout, kind = group.layout, group.kind
    frame = _sensor.emit_frame(cx, model, int(layout.sensor_objtype[index]), int(layout.sensor_objid[index]))
    position, matrix, quat = frame
    if kind == SensorType.FRAMEPOS:
        value = position
    elif kind == SensorType.FRAMEQUAT:
        value = quat
    else:
        axis = int(kind) - int(SensorType.FRAMEXAXIS)
        value = cx.temp(1, 3)
        for row in range(3):
            cx.issue('copy', value.cols(row), matrix.cols(3 * row + axis))
    for tile in frame:
        if tile != value:
            cx.release(tile)
    if referenced:
        reference = _sensor.emit_frame(cx, model, int(layout.sensor_reftype[index]), int(layout.sensor_refid[index]))
        result = _sensor.emit_to_ref(cx, kind, value, reference)
        for tile in (*reference, value):
            cx.release(tile)
        return result
    return value


def emit(cx, model, constants=None):
    """Update only this family's resident sensordata rows; no transfers."""
    if model.opt.disableflags & DisableBit.SENSOR:
        return
    for group in groups(model):
        layout = group.layout
        packed = cx.temp(len(layout.address), 1)
        for indices, referenced in group.references:
            for index in indices:
                site = int(layout.sensor_objid[index])
                if group.kind == SensorType.MAGNETOMETER:
                    magnetic = cx.temp(1, 3)
                    for axis, coefficient in enumerate(model.opt.magnetic):
                        cx.issue('fill', magnetic.cols(axis), magnetic.cols(axis), float(coefficient))
                    value = _math.emit_mat_t_vec(cx, cx.fields['site_xmat'].rows(site, 1), magnetic)
                    cx.release(magnetic)
                elif group.kind == SensorType.CAMPROJECTION:
                    value = _projection(cx, group, index, site, int(layout.sensor_refid[index]))
                else:
                    value = _pose(cx, model, group, index, referenced)
                width = value.shape[1]
                for col in range(width):
                    cx.issue('copy', packed.rows(int(index) * width + col, 1), value.cols(col))
                cx.release(value)
        _sensor.emit_cutoff(cx, layout, packed)
        _sensor.emit_put(cx, layout, packed)
        cx.release(packed)


def _build(model, group):
    cx = _conv.Context(group)
    model = model.cast(np.float32)
    families = () if model.opt.disableflags & DisableBit.SENSOR else groups(model)
    if not families:
        @nki.jit
        def identity(field):
            return field

        target = 'sensordata' if model.nsensordata else 'xquat'
        tail = (model.nsensordata, 1) if model.nsensordata else (model.nbody, 4)
        return _sensor._WritebackKernel(BINDING.segment, BINDING.reads, BINDING.writes, group,
                                       cx.instructions, 0, identity, ((128, group, *tail),),
                                       input_names=(target,), output_names=(target,))

    sizes = {'sensordata': (model.nsensordata, 1), 'xquat': (model.nbody, 4)}
    for pos, mat, _, _, size in _sensor._FIELDS.values():
        sizes[pos] = (getattr(model, size), 3)
        sizes[mat] = (getattr(model, size), 9)

    needed = {'sensordata'}
    for family in families:
        if family.kind == SensorType.MAGNETOMETER:
            needed.add('site_xmat')
        elif family.kind == SensorType.CAMPROJECTION:
            needed.update(('site_xpos', 'cam_xpos', 'cam_xmat'))
        else:
            layout = family.layout
            for objtype in set(layout.sensor_objtype) | set(layout.sensor_reftype[layout.sensor_refid != -1]):
                if objtype != ObjType.UNKNOWN:
                    if objtype not in _sensor._FIELDS:
                        raise NotImplementedError(f'frame object type {objtype}')
                    needed.update(_sensor._FIELDS[objtype][:2])
                    needed.add('xquat')
    names = tuple(name for name in BINDING.reads if name in needed)
    for name in names:
        cx.fields[name] = cx.temp(*sizes[name])
    emit(cx, model)
    output = cx.fields['sensordata'].slot
    sources = tuple(cx.fields[name].slot for name in names)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def measurements(first, second=None, third=None, fourth=None, fifth=None, sixth=None,
                     seventh=None, eighth=None, ninth=None, tenth=None, eleventh=None, twelfth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(sources)):
            nisa.dma_copy(dst=slots[sources[index]], src=args[index])
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    cx.instructions['DMA'] += len(names) + 1
    return _sensor._WritebackKernel(BINDING.segment, BINDING.reads, BINDING.writes, group,
                                   cx.instructions, cx.peak, measurements,
                                   tuple(shapes[slot] for slot in sources), input_names=names)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
