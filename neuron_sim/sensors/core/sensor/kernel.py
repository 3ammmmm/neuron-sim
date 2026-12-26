"""Build-time sensor emitters. Tiles are float32 [128,G,rows,components].

put and cutoff update borrowed tiles in place; other emitters return new
caller-owned tiles. Frame and motion specialize on a single static object.
The measurement wrappers are not physical segments.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.sensors.core.sensor.static import BINDING as BINDING
from neuron_sim.sensors.core.sensor.static import frame_groups, table
from neuron_sim.types import DisableBit, ObjType, SensorType

_FIELDS = {
    ObjType.BODY: ('xipos', 'ximat', None, 'body_iquat', 'nbody'),
    ObjType.XBODY: ('xpos', 'xmat', None, None, 'nbody'),
    ObjType.GEOM: ('geom_xpos', 'geom_xmat', 'geom_bodyid', 'geom_quat', 'ngeom'),
    ObjType.SITE: ('site_xpos', 'site_xmat', 'site_bodyid', 'site_quat', 'nsite'),
    ObjType.CAMERA: ('cam_xpos', 'cam_xmat', 'cam_bodyid', 'cam_quat', 'ncam'),
}


def emit_put(cx, layout, values):
    """Scatter packed scalar rows, one copy per contiguous address run."""
    if values.shape != (len(layout.address), 1):
        raise ValueError('expected one packed scalar row per component')
    target = cx.fields['sensordata']
    if values.slot == target.slot and len(layout.address):
        snapshot = cx.binary('copy', values)
        _conv.scatter_static(cx, target, layout.address, snapshot)
        cx.release(snapshot)
    else:
        _conv.scatter_static(cx, target, layout.address, values)


def emit_cutoff(cx, layout, values):
    """Clamp enabled runs only; comparisons preserve NaNs and untouched bits."""
    if values.shape != (len(layout.address), 1):
        raise ValueError('expected one packed scalar row per component')
    start = 0
    policies = tuple(zip(layout.cutoff_real, layout.cutoff_positive, layout.component_cutoff, strict=True))
    while start < len(policies):
        real, positive, limit = policies[start]
        end = start + 1
        while end < len(policies) and policies[end] == policies[start]:
            end += 1
        if real or positive:
            part = values.rows(start, end - start)
            bound = cx.temp(*part.shape)
            cx.issue('fill', bound, bound, float(limit))
            mask = cx.binary('greater', part, bound)
            cx.issue('copy_if', part, bound, mask)
            if real:
                cx.issue('fill', bound, bound, -float(limit))
                cx.issue('greater', mask, bound, part)
                cx.issue('copy_if', part, bound, mask)
            cx.release(mask)
            cx.release(bound)
        start = end


def _filled(cx, width, value=0.):
    tile = cx.temp(1, width)
    cx.issue('fill', tile, tile, value)
    return tile


def _owner(model, kind, index):
    field = _FIELDS[kind][2]
    return index if field is None else int(getattr(model, field)[index])


def emit_frame(cx, model, objtype, objid):
    """World position, row-major orientation and wxyz quaternion of the frame."""
    frame_groups(model, objtype, objid)
    if objtype == ObjType.UNKNOWN:
        pos, mat, quat = (_filled(cx, width) for width in (3, 9, 4))
        for col in (0, 4, 8):
            cx.issue('fill', mat.cols(col), mat.cols(col), 1.)
        cx.issue('fill', quat.cols(0), quat.cols(0), 1.)
    else:
        position, matrix, _, rotation, _ = _FIELDS[objtype]
        pos = cx.binary('copy', cx.fields[position].rows(objid, 1))
        mat = cx.binary('copy', cx.fields[matrix].rows(objid, 1))
        base = cx.fields['xquat'].rows(_owner(model, objtype, objid), 1)
        if rotation is None:
            quat = cx.binary('copy', base)
        else:
            local = cx.temp(1, 4)
            for col, component in enumerate(getattr(model, rotation)[objid]):
                cx.issue('fill', local.cols(col), local.cols(col), float(component))
            quat = _math.emit_quat_mul(cx, base, local)
            cx.release(local)
    return pos, mat, quat


def emit_to_ref(cx, kind, value, reference):
    """Transform a world point, axis or quaternion to the reference frame."""
    pos, mat, quat = reference
    if kind == SensorType.FRAMEQUAT:
        inverse = _math.emit_quat_inv(cx, quat)
        result = _math.emit_quat_mul(cx, inverse, value)
        cx.release(inverse)
        return result
    if kind == SensorType.FRAMEPOS:
        relative = cx.binary('sub', value, pos)
        result = _math.emit_mat_t_vec(cx, mat, relative)
        cx.release(relative)
        return result
    if kind not in (SensorType.FRAMEXAXIS, SensorType.FRAMEYAXIS, SensorType.FRAMEZAXIS):
        raise ValueError(f'not a pose sensor: {kind}')
    return _math.emit_mat_t_vec(cx, mat, value)


def _shift(cx, motion, offset):
    linear = _math.emit_cross(cx, motion.cols(0, 3), offset)
    cx.issue('add', linear, motion.cols(3, 3), linear)
    return linear


def _motion(cx, model, kind, index, acceleration):
    frame_groups(model, kind, index)
    if kind == ObjType.UNKNOWN:
        return _filled(cx, 6)
    body = _owner(model, kind, index)
    moving = model.body_dofnum[model.body_weldid[body]] != 0
    if not moving and not acceleration:
        return _filled(cx, 6)
    offset = cx.binary('sub', cx.fields[_FIELDS[kind][0]].rows(index, 1),
                       cx.fields['subtree_com'].rows(int(model.body_rootid[body]), 1))
    source = cx.fields['cacc' if acceleration else 'cvel'].rows(body, 1)
    linear = _shift(cx, source, offset)
    if acceleration and moving:
        velocity = cx.fields['cvel'].rows(body, 1)
        shifted = _shift(cx, velocity, offset)
        correction = _math.emit_cross(cx, velocity.cols(0, 3), shifted)
        cx.issue('add', linear, linear, correction)
        cx.release(correction)
        cx.release(shifted)
    cx.release(offset)
    result = cx.temp(1, 6)
    cx.issue('copy', result.cols(0, 3), source.cols(0, 3))
    cx.issue('copy', result.cols(3, 3), linear)
    cx.release(linear)
    return result


def emit_object_velocity(cx, model, objtype, objid):
    """World angular/linear velocity at the object origin, in that order."""
    return _motion(cx, model, objtype, objid, False)


def emit_object_acceleration(cx, model, objtype, objid):
    """World angular/classical linear acceleration at the object origin."""
    return _motion(cx, model, objtype, objid, True)


class _WritebackKernel(_conv.Kernel):
    def batches(self, data):
        """Pack just the bound buffers; don't materialize unrelated camera images."""
        size = 128 * self.G
        for start in range(0, data.nenv, size):
            indices = np.arange(start, start + size)
            indices[indices >= data.nenv] = 0
            yield tuple(getattr(data, name)[indices].reshape(shape)
                        for name, shape in zip(self.input_names, self.shapes, strict=True))


def build(m, G=1, *, operation='writeback', types=(), objtype=ObjType.XBODY, objid=0,
          kind=SensorType.FRAMEPOS):
    """Default Data wrapper finalizes existing raw readings (cutoff + put).

    Explicit operations are single-emitter probes with raw SBUF-shaped I/O,
    not Data segments. Neither form computes or dispatches a sensor family.
    """
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    types = tuple(sorted(set(types)))
    key = (__name__, G, operation, types, objtype, objid, kind)
    return m.cache(key, lambda: _build(m, G, operation, types, objtype, objid, kind))


def _build(model, group, operation, types, objtype, objid, kind):
    cx = _conv.Context(group)

    def field(name, rows, width):
        cx.fields[name] = cx.temp(rows, width)
        return cx.fields[name]

    if operation == 'writeback':
        if model.nsensordata:
            target = field('sensordata', model.nsensordata, 1)
            layout = table(model, types or set(model.sensor_type))
            if len(layout.address) and not model.opt.disableflags & DisableBit.SENSOR:
                packed = _conv.gather_static(cx, target, layout.address)
                emit_cutoff(cx, layout, packed)
                emit_put(cx, layout, packed)
                cx.release(packed)
            results = (target,)
        else:
            results = (field('xquat', model.nbody, 4),)
    elif operation in ('put', 'cutoff'):
        layout = table(model, types)
        if not len(layout.address):
            raise ValueError('probe needs a nonempty sensor table')
        if operation == 'put':
            target = field('sensordata', model.nsensordata, 1)
        values = field('values', len(layout.address), 1)
        if operation == 'put':
            emit_put(cx, layout, values)
            results = (target,)
        else:
            emit_cutoff(cx, layout, values)
            results = (values,)
    elif operation == 'to_ref':
        value = field('value', 1, 4 if kind == SensorType.FRAMEQUAT else 3)
        pos = field('pos', 1, 3) if kind == SensorType.FRAMEPOS else None
        mat = field('mat', 1, 9) if kind != SensorType.FRAMEQUAT else None
        quat = field('quat', 1, 4) if kind == SensorType.FRAMEQUAT else None
        results = (emit_to_ref(cx, kind, value, (pos, mat, quat)),)
    elif operation in ('frame', 'object_velocity', 'object_acceleration'):
        frame_groups(model, objtype, objid)
        if objtype != ObjType.UNKNOWN:
            pos, mat, _, _, size = _FIELDS[objtype]
            body = _owner(model, objtype, objid)
            moving = model.body_dofnum[model.body_weldid[body]] != 0
            if moving or operation != 'object_velocity':
                field(pos, getattr(model, size), 3)
            if operation == 'frame':
                field(mat, getattr(model, size), 9)
                field('xquat', model.nbody, 4)
            else:
                if moving or operation == 'object_acceleration':
                    field('subtree_com', model.nbody, 3)
                if moving:
                    field('cvel', model.nbody, 6)
                if operation == 'object_acceleration':
                    field('cacc', model.nbody, 6)
        if operation == 'frame':
            results = emit_frame(cx, model, objtype, objid)
        else:
            emit = emit_object_velocity if operation == 'object_velocity' else emit_object_acceleration
            results = (emit(cx, model, objtype, objid),)
    else:
        raise ValueError(f'unknown sensor emitter: {operation}')
    reads = tuple(cx.fields)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(tile.slot for tile in results)
    cx.instructions['DMA'] += len(reads) + len(outputs)

    @nki.jit
    def probe(first=None, second=None, third=None, fourth=None):
        args = (first, second, third, fourth)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        arrays = []
        for index in outputs:
            array = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=array, src=slots[index])
            arrays.append(array)
        return tuple(arrays)

    if operation == 'writeback':
        return _WritebackKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                                probe, shapes[:len(reads)], input_names=reads, output_names=reads)
    writes = {'frame': ('pos', 'mat', 'quat'), 'put': ('sensordata',), 'cutoff': ('values',)}
    return _conv.Kernel(BINDING.segment, reads, writes.get(operation, (operation,)), group,
                        cx.instructions, cx.peak, probe, shapes[:len(reads)])
